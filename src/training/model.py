import torch
from torch import nn
import torch.nn.functional as F


class NaiveAttention(nn.Module):
    """
    Scaled dot-product attention.
    Naive implementation - readable per-head reference. See FusedMHA for the fast version.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        head_size = config.embed_dim // config.n_heads
        self.head_size = head_size
        self.key = nn.Linear(config.embed_dim, head_size, bias=False)
        self.query = nn.Linear(config.embed_dim, head_size, bias=False)
        self.value = nn.Linear(config.embed_dim, head_size, bias=False)
        self.dropout = nn.Dropout(config.dropout)

        nn.init.normal_(self.key.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.query.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.value.weight, mean=0.0, std=0.02)

        self.scale_factor = torch.sqrt(torch.tensor(head_size))
        self.register_buffer('mask', torch.ones((config.context_len, config.context_len)).tril())
        if config.rotary:
            # Positions m = 0..context_len-1, along the sequence axis: (1, context_len, 1)
            m = torch.arange(config.context_len).view(1, config.context_len, 1)
            # theta_i = 10000^(-2(i-1)/d), one per pair of channels
            i = torch.arange(self.head_size / 2) # Equal to (i - 1) in the paper
            theta = 10000 ** (-2 * i / self.head_size)
            # Repeat so both channels of a pair share an angle: [a, b] -> [a, a, b, b], shape (1, 1, head_size)
            theta = theta.repeat_interleave(2).view(1, 1, self.head_size)
            # Angles m * theta_i for every position and channel: (1, context_len, head_size).
            # They don't depend on the input, so cos/sin are computed once here, in float32
            # (bf16 loses precision at large positions). Non-persistent: they're derived from
            # the config, so there's no need to store them in checkpoints.
            angles = m * theta
            self.register_buffer('rotary_cos', torch.cos(angles), persistent=False)
            self.register_buffer('rotary_sin', torch.sin(angles), persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        if self.config.rotary:
            k = self._rotary_embedding(k)
            q = self._rotary_embedding(q)
        out = q @ k.transpose(-2, -1) / self.scale_factor
        # Slice the mask to [:T, :T], otherwise this breaks when a shorter
        # input than context_len is fed in, such as during generation.
        out = out.masked_fill(self.mask[:T, :T] == 0, float('-inf'))
        out = F.softmax(out, dim=-1)
        out = self.dropout(out)
        out = out @ v
        return out

    def _rotary_embedding(self, x):
        B, T, C = x.shape
        # Match x's device and dtype, so this follows model.to() and works under bf16/autocast
        x2 = torch.empty_like(x)
        x2[..., ::2] = -x[..., 1::2]
        x2[..., 1::2] = x[..., ::2]
        # Slice to the incoming sequence length, and cast to x's dtype so the
        # result isn't promoted to float32 (no-op when x is already float32)
        cos = self.rotary_cos[:, :T].to(x.dtype)
        sin = self.rotary_sin[:, :T].to(x.dtype)
        # Apply rotation (equation 34)
        return x * cos + x2 * sin


class NaiveMHA(nn.Module):
    """
    Multi-head attention.
    Naive implementation - readable per-head reference. See FusedMHA for the fast version.
    """
    def __init__(self, config):
        super().__init__()
        self.heads = nn.ModuleList([NaiveAttention(config) for _ in range(config.n_heads)])
        self.proj = nn.Linear(config.embed_dim, config.embed_dim)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        out = [head(x) for head in self.heads]
        out = torch.concat(out, dim=-1)
        out = self.proj(out)
        out = self.dropout(out)
        return out


class FusedMHA(nn.Module):
    """
    Multi-head attention with all heads fused into batched tensor ops.
    Computes the same function as NaiveMHA (checked in notebooks/mha_fused.ipynb).
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.head_size = config.embed_dim // config.n_heads
        # NaiveMHA has a key, query and value layer per head: 3 * n_heads layers that are C x C//n_heads.
        # Stacked together they form this one C x 3C layer, and forward() reshapes its output so each
        # head gets its own slice. It's the same math, but a few large ops instead of many small ones,
        # which uses the GPU much better and avoids looping over the heads in Python.
        self.qkv = nn.Linear(config.embed_dim, 3 * config.embed_dim, bias=False)
        self.proj = nn.Linear(config.embed_dim, config.embed_dim)
        nn.init.normal_(self.qkv.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        self.dropout = nn.Dropout(config.dropout)

        self.scale_factor = torch.sqrt(torch.tensor(self.head_size))
        self.register_buffer('mask', torch.ones((config.context_len, config.context_len)).tril())
        if config.rotary:
            # Positions m = 0..context_len-1, along the sequence axis: (1, context_len, 1)
            m = torch.arange(config.context_len).view(1, config.context_len, 1)
            # theta_i = 10000^(-2(i-1)/d), one per pair of channels
            i = torch.arange(self.head_size / 2) # Equal to (i - 1) in the paper
            theta = 10000 ** (-2 * i / self.head_size)
            # Repeat so both channels of a pair share an angle: [a, b] -> [a, a, b, b], shape (1, 1, head_size)
            theta = theta.repeat_interleave(2).view(1, 1, self.head_size)
            # Angles m * theta_i for every position and channel: (1, context_len, head_size).
            # They don't depend on the input, so cos/sin are computed once here, in float32
            # (bf16 loses precision at large positions). Non-persistent: they're derived from
            # the config, so there's no need to store them in checkpoints.
            angles = m * theta
            self.register_buffer('rotary_cos', torch.cos(angles), persistent=False)
            self.register_buffer('rotary_sin', torch.sin(angles), persistent=False)

    def forward(self, x, layer_cache=None, start=0):
        # x holds T tokens at positions start..start+T-1. Without a cache, start is 0 and x is the
        # whole sequence. With one, the keys and values of positions before start come from layer_cache.
        B, T, C = x.shape
        assert start + T <= self.config.context_len, "Cache overflow"
        qkv = self.qkv(x) # (B, T, 3C)
        q, k, v = qkv.split(C, dim=-1) # Each (B, T, C)
        # Split the channels into heads and move the heads next to the batch dim, so everything
        # below runs on all heads at once: (B, T, C) -> (B, T, n_heads, head_size) -> (B, n_heads, T, head_size)
        q = q.view(B, T, self.config.n_heads, self.head_size).transpose(1, 2)
        k = k.view(B, T, self.config.n_heads, self.head_size).transpose(1, 2)
        v = v.view(B, T, self.config.n_heads, self.head_size).transpose(1, 2)
        if self.config.rotary:
            # Rotate by the tokens' actual positions, which only start at 0 without a cache
            k = self._rotary_embedding(k, start=start)
            q = self._rotary_embedding(q, start=start)
        if layer_cache is not None:
            # Store the new keys and values, then attend over all positions so far.
            # Keys are stored already rotated. That stays correct, because a token's rotation
            # only depends on its position, and that never changes.
            layer_cache.k[:, :, start:start + T] = k
            layer_cache.v[:, :, start:start + T] = v
            k = layer_cache.k[:, :, :start + T]
            v = layer_cache.v[:, :, :start + T]
        out = q @ k.transpose(-2, -1) / self.scale_factor # (B, n_heads, T, start + T)
        # Rows are the queries of positions start..start+T-1, columns the keys of positions 0..start+T-1,
        # so the causal mask is sliced the same way. Without a cache this is [:T, :T], and for
        # a single decoded token it's one row of all ones.
        out = out.masked_fill(self.mask[start:start + T, :start + T] == 0, float('-inf'))
        out = F.softmax(out, dim=-1)
        out = self.dropout(out)
        out = out @ v # (B, n_heads, T, head_size)
        # Put the heads back side by side: (B, T, C). Same layout as torch.concat() over
        # the heads in NaiveMHA, so proj sees the channels in the same order.
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj(out)
        out = self.dropout(out)
        return out

    def decode(self, x, layer_cache, pos):
        """
        One decoding step: x is the newest token (B, 1, C), at position pos, a (1,) long tensor.
        Computes the same as forward(x, layer_cache, start=pos), but with every shape fixed, so it can be
        torch.compile'd once and reused for every step. forward() slices the cache to :start+T, and with
        start changing every step, a compiled forward() would keep recompiling.
        """
        B, _, C = x.shape
        qkv = self.qkv(x) # (B, 1, 3C)
        q, k, v = qkv.split(C, dim=-1) # Each (B, 1, C)
        q = q.view(B, 1, self.config.n_heads, self.head_size).transpose(1, 2) # (B, n_heads, 1, head_size)
        k = k.view(B, 1, self.config.n_heads, self.head_size).transpose(1, 2)
        v = v.view(B, 1, self.config.n_heads, self.head_size).transpose(1, 2)
        if self.config.rotary:
            # Indexing with the position tensor, instead of slicing with an int, keeps the shape fixed: (1, 1, head_size)
            cos = self.rotary_cos[:, pos]
            sin = self.rotary_sin[:, pos]
            k = self._rotate(k, cos, sin)
            q = self._rotate(q, cos, sin)
        # Write the new key and value at pos. Unlike a slice, index_copy_ takes the position as a tensor.
        layer_cache.k.index_copy_(2, pos, k)
        layer_cache.v.index_copy_(2, pos, v)
        # Attend over the whole cache, all context_len slots, and mask out the ones after pos, which
        # aren't filled yet. Row pos of the causal mask is exactly that: ones up to pos, zeros after.
        # Scoring the empty slots too is wasted work, but on the GPU it's cheaper than changing shapes.
        out = q @ layer_cache.k.transpose(-2, -1) / self.scale_factor # (B, n_heads, 1, context_len)
        out = out.masked_fill(self.mask[pos] == 0, float('-inf'))
        out = F.softmax(out, dim=-1)
        out = self.dropout(out)
        out = out @ layer_cache.v # (B, n_heads, 1, head_size)
        out = out.transpose(1, 2).contiguous().view(B, 1, C)
        out = self.proj(out)
        out = self.dropout(out)
        return out

    def _rotary_embedding(self, x, start=0):
        # x is (B, n_heads, T, head_size) here, so take T from the second to last dim
        T = x.shape[-2]
        # Slice to the tokens' positions. (1, T, head_size) broadcasts over the batch and head dims.
        cos = self.rotary_cos[:, start:start + T]
        sin = self.rotary_sin[:, start:start + T]
        return self._rotate(x, cos, sin)

    def _rotate(self, x, cos, sin):
        # Match x's device and dtype, so this follows model.to() and works under bf16/autocast
        x2 = torch.empty_like(x)
        x2[..., ::2] = -x[..., 1::2]
        x2[..., 1::2] = x[..., ::2]
        # Cast cos and sin to x's dtype so the result isn't promoted to float32
        # (no-op when x is already float32)
        cos = cos.to(x.dtype)
        sin = sin.to(x.dtype)
        # Apply rotation (equation 34)
        return x * cos + x2 * sin


class FFN(nn.Module):
    """Feed-forward network"""
    def __init__(self, config):
        super().__init__()
        linear1 = nn.Linear(config.embed_dim, config.embed_dim * 4)
        linear2 = nn.Linear(config.embed_dim * 4, config.embed_dim)
        nn.init.normal_(linear1.weight, mean=0.0, std=0.02)
        nn.init.normal_(linear2.weight, mean=0.0, std=0.02)
        self.ffn = nn.Sequential(
            linear1,
            nn.GELU(approximate='tanh'),
            linear2,
            nn.Dropout(config.dropout)
        )

    def forward(self, x):
        return self.ffn(x)


class Block(nn.Module):
    """Decoder layer"""
    def __init__(self, config):
        super().__init__()
        # NOTE: Unlike in the original Attention is all you need paper,
        # this decoder only has 1 MHA and 1 FFN. This is because we don't have
        # an encoder, so we drop the cross-attention sublayer that receives encoder data as input.
        # Fused and naive compute the same function, but their weights are laid out
        # differently, so checkpoints of one don't load into the other.
        self.mha = FusedMHA(config) if config.fused_attention else NaiveMHA(config)
        self.ln1 = nn.LayerNorm(config.embed_dim)
        self.ffn = FFN(config)
        self.ln2 = nn.LayerNorm(config.embed_dim)

    def forward(self, x, layer_cache=None, start=0):
        # This is a GPT-2 style pre-norm. The original AIAYN paper uses post-norm.
        if isinstance(self.mha, FusedMHA):
            attn = self.mha(self.ln1(x), layer_cache=layer_cache, start=start)
        else:
            # The naive layers are a readable reference only, and don't support the KV cache
            if layer_cache is not None or start != 0:
                raise ValueError('The KV cache requires fused attention (config.fused_attention=True)')
            attn = self.mha(self.ln1(x))
        x = x + attn
        x = x + self.ffn(self.ln2(x))
        return x

    def decode(self, x, layer_cache, pos):
        """One decoding step with fixed shapes, see FusedMHA.decode"""
        if not isinstance(self.mha, FusedMHA):
            raise ValueError('The KV cache requires fused attention (config.fused_attention=True)')
        x = x + self.mha.decode(self.ln1(x), layer_cache, pos)
        x = x + self.ffn(self.ln2(x))
        return x


class Model(nn.Module):
    def __init__(self, config, device):
        super().__init__()
        self.config = config
        self.device = device
        self.tok_embed = nn.Embedding(config.vocab_size, config.embed_dim)
        if not config.rotary:
            self.pos_embed = nn.Embedding(config.context_len, config.embed_dim)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        self.ln = nn.LayerNorm(config.embed_dim)
        # Init weights to N(0, 0.02). This helps bring the initial loss of the untrained
        # model down, so we don't spend hundreds of iterations just fighting
        # the randomly initialized weights. Also applied to linear layers.
        nn.init.normal_(self.tok_embed.weight, mean=0.0, std=0.02)
        if not config.rotary:
            nn.init.normal_(self.pos_embed.weight, mean=0.0, std=0.02)

    def forward(self, x, cache=None):
        """
        x: (B, T) token ids. With a KV cache (fused attention only), x holds just the new tokens,
        which continue from position cache.pos. Returns logits for x's positions: (B * T, vocab_size).
        """
        B, T = x.shape
        tok_emb = self.tok_embed(x) # (B, T, embed_dim)
        # Position of the first token in x. Everything before it is already in the cache.
        start = cache.pos if cache is not None else 0
        if self.config.rotary:
            # Positions are applied inside attention, by rotating the queries and keys
            out = tok_emb
        else:
            # Learned positional embeddings of positions start..start+T-1
            pos_emb = self.pos_embed(torch.arange(start, start + T, device=self.device)) # (T, embed_dim)
            out = pos_emb + tok_emb # (T, embed_dim) + (B, T, embed_dim) = (B, T, embed_dim) (broadcasting)
        for i, block in enumerate(self.blocks):
            # Each layer keeps its own keys and values
            layer_cache = cache[i] if cache is not None else None
            out = block(out, layer_cache=layer_cache, start=start) # (B, T, embed_dim)
        if cache is not None:
            # Every layer has now written positions start..start+T-1, so advance once, by T
            # (T is the prompt length during prefill, 1 during decoding)
            cache.pos += T
        out = self.ln(out)
        # Weight tying - the token embedding weights are reused as the output layer
        logits = out @ self.tok_embed.weight.T # (B, T, vocab_size)
        B, T, C = logits.shape
        logits = logits.view(B * T, C)
        return logits

    def decode(self, x, cache, pos):
        """
        One decoding step with fixed shapes, so it can be torch.compile'd (see FusedMHA.decode).
        x: (B, 1), the newest token, at position pos, a (1,) long tensor. Returns its logits: (B, vocab_size).
        Unlike forward(), this doesn't advance cache.pos. A compiled function shouldn't change
        Python state, so the caller advances both pos and cache.pos.
        """
        B, _ = x.shape
        out = self.tok_embed(x) # (B, 1, embed_dim)
        if not self.config.rotary:
            out = out + self.pos_embed(pos) # (1, embed_dim) broadcasts over the batch
        for i, block in enumerate(self.blocks):
            out = block.decode(out, cache[i], pos) # (B, 1, embed_dim)
        out = self.ln(out)
        logits = out @ self.tok_embed.weight.T # (B, 1, vocab_size)
        return logits.view(B, -1)
