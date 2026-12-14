from dataclasses import dataclass, asdict, replace
import json
from pathlib import Path
from time import time
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.logger import get_logger
from src.tokenizer.tokenizer import Tokenizer
from src.training.compile import compile_model
from src.training.data import get_batch
from src.training.generate import Generator

# Resolve relative to this file so paths work no matter the cwd (e.g. notebooks/).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / 'data'


# ---------------------------------------------------------------------------
# Configuration. Edit the defaults here, then restart the notebook.
# ---------------------------------------------------------------------------

@dataclass
class Config:
    """Model architecture (+ a few things the model/optimizer need).

    This is what gets saved into checkpoints, so keep it to things that
    define the model.
    """
    vocab_size: int = 4096
    context_len: int = 512
    n_layers: int = 8
    n_heads: int = 8
    embed_dim: int = 512
    batch_size: int = 64
    dropout: float = 0.0
    weight_decay: float = 0.1
    rotary: bool = False
    fused_attention: bool = False

    def dict(self):
        return asdict(self)


@dataclass
class TrainConfig:
    """Training run settings"""
    learning_rate: float = 6e-4
    min_lr_ratio: float = 0.1 # min_lr = learning_rate * min_lr_ratio
    warmup_ratio: float = 1 / 30 # warmup_steps = n_steps * warmup_ratio
    grad_clip: float = 1.0
    # Chinchilla-style token budget: n_tokens = num_params * tokens_per_param.
    tokens_per_param: int = 20
    # Hard override of the number of steps. None -> derived from tokens_per_param.
    max_steps: int | None = None

    eval_interval_steps: int = 500
    n_eval_steps: int = 100
    num_samples: int = 4 # samples printed at each eval
    sample_prompt: str = 'Once upon a time'
    sample_max_len: int = 100
    seed: int = 42
    compile: bool = True

    tokenizer_path: Path = DATA_DIR / 'tokenizer' / 'tokenizer.json'
    train_data_path: Path = DATA_DIR / 'tokenizer' / 'train_data.dat'
    val_data_path: Path = DATA_DIR / 'tokenizer' / 'val_data.dat'
    # None -> derived from the model shape, see checkpoint_path_for().
    checkpoint_path: Path | None = None
    # Resume from checkpoint_path if it exists.
    resume: bool = True


def checkpoint_path_for(config, train_config):
    """Checkpoint path for a run. Defaults to a name derived from the model shape,
    so changing the model size doesn't accidentally resume a different model."""
    if train_config.checkpoint_path is not None:
        return Path(train_config.checkpoint_path)
    name = f'checkpoint-{config.n_layers}l-{config.n_heads}h-{config.embed_dim}d-{config.context_len}ctx'
    if config.rotary:
        # Rotary and learned positional embeddings are different models, keep them apart.
        # No suffix for learned, so existing checkpoints keep their names.
        name += '-rope'
    if config.fused_attention:
        # Fused attention stores its weights under different keys, so its checkpoints
        # can't be resumed into a naive model or vice versa. No suffix for naive, so
        # existing checkpoints keep their names.
        name += '-fused'
    return DATA_DIR / 'checkpoints' / f'{name}.pt'


def losses_path_for(checkpoint_path):
    """Loss history file stored next to a checkpoint: checkpoint-x.pt -> checkpoint-x-losses.json"""
    checkpoint_path = Path(checkpoint_path)
    return checkpoint_path.with_name(f'{checkpoint_path.stem}-losses.json')


def load_losses(checkpoint_path):
    """Loss history of a run, or None if it has none. Keys:
    train_losses - per-step training loss, index i -> step i (empty if it wasn't recorded)
    eval_steps, eval_train_losses, val_losses - losses estimated by evaluate() at eval steps"""
    path = losses_path_for(checkpoint_path)
    if not path.is_file():
        return None
    with open(path) as f:
        return json.load(f)


def save_losses(checkpoint_path, losses):
    path = losses_path_for(checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp file and rename, so an interrupted write can't corrupt the history
    tmp = path.with_suffix('.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(losses, f)
    tmp.replace(path)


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


class WarmupCosineLR(torch.optim.lr_scheduler.LRScheduler):
    def __init__(self, optimizer, warmup_steps, total_steps, min_lr, last_epoch=-1):
        # Set attributes before super().__init__(), because it calls get_lr()
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        step = self.last_epoch  # Incremented each time scheduler.step() is called
        lrs = []
        # Iterate over every optim group
        for base_lr in self.base_lrs:
            if step < self.warmup_steps:
                # Still warming up -> linear ramp-up
                lr = base_lr * (step + 1) / self.warmup_steps
            elif step >= self.total_steps:
                # Beyond total_steps we don't decay the LR anymore
                lr = self.min_lr
            else:
                # Apply cosine decay
                progress = (step - self.warmup_steps) / (self.total_steps - self.warmup_steps)
                lr = self.min_lr + 0.5 * (base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
            lrs.append(lr)
        return lrs


def configure_optimizer(model, learning_rate):
    """
    Configure optimizer. Create 2 groups of params - some will have
    weight decay (regularization) applied and some not.

    Biases, LayerNorm and Embedding weights are exluded from weight decay.
    """
    # The reasons are as follows:
    # 1. Decaying biases offers almost no regularization.
    # 2. Embeddings are lookup tables. For rare tokens, their weights would
    #    get shrunk to zero between the infrequent updates.
    # 3. Weight decay pulls parameters toward 0, but the natural value
    #    for LayerNorm's gain is 1, so decaying it keeps shrinking
    #    the signal for no benefit, because these few per-channel
    #    parameters can't overfit.
    decay = set()
    no_decay = set()
    # Iterate over all modules in the model
    for module_name, module in model.named_modules():
        # Then over each parameter in the module
        for param_name, param in module.named_parameters():
            full_param_name = '%s.%s' % (module_name, param_name) if module_name else param_name
            if param_name.endswith('bias'):
                no_decay.add(full_param_name)
            elif param_name.endswith('weight') and isinstance(module, nn.Linear):
                decay.add(full_param_name)
            elif param_name.endswith('weight') and isinstance(module, (nn.LayerNorm, nn.Embedding)):
                no_decay.add(full_param_name)

    # Validate that we considered every parameter
    param_dict = {param_name: param for param_name, param in model.named_parameters()}
    inter_params = decay & no_decay
    union_params = decay | no_decay
    assert len(inter_params) == 0, "parameters %s made it into both decay/no_decay sets!" % (str(inter_params), )
    assert len(param_dict.keys() - union_params) == 0, "parameters %s were not separated into either decay/no_decay set!" \
                                                % (str(param_dict.keys() - union_params), )

    optim_groups = [
        {"params": [param_dict[pn] for pn in sorted(list(decay))], "weight_decay": model.config.weight_decay},
        {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0},
    ]
    optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=[0.9, 0.95])
    return optimizer


@torch.no_grad()
def evaluate(model, config, train_fp, val_fp, n_eval_steps=200, device=None):
    """Estimate the model loss on the train and val splits"""
    model.eval()
    train_loss = 0.0
    val_loss = 0.0
    for step in range(n_eval_steps):
        xt, yt = get_batch(train_fp, block_size=config.context_len,
                           batch_size=config.batch_size, device=device)
        pred = model(xt)
        loss = F.cross_entropy(pred, yt.view(-1))
        train_loss += loss.item()

        xv, yv = get_batch(val_fp, block_size=config.context_len,
                           batch_size=config.batch_size, device=device)
        pred = model(xv)
        loss = F.cross_entropy(pred, yv.view(-1))
        val_loss += loss.item()
    train_loss = train_loss / n_eval_steps
    val_loss = val_loss / n_eval_steps
    model.train()
    return train_loss, val_loss

# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def sync_device(device):
    """Block until all queued GPU work is done (MPS/CUDA ops are async)"""
    if device.type == 'mps':
        torch.mps.synchronize()
    elif device.type == 'cuda':
        torch.cuda.synchronize()


def empty_device_cache(device):
    if device.type == 'mps':
        torch.mps.empty_cache()
    elif device.type == 'cuda':
        torch.cuda.empty_cache()


def count_params(config):
    """Number of parameters of a model with this config (built on the CPU, not kept)"""
    model = Model(config, torch.device('cpu'))
    return sum(p.numel() for p in model.parameters())


def compute_n_steps(config, train_config, num_params=None):
    """Total number of optimizer steps for the run"""
    if train_config.max_steps is not None:
        return train_config.max_steps
    if num_params is None:
        num_params = count_params(config)
    tok_budget = num_params * train_config.tokens_per_param
    return tok_budget // (config.batch_size * config.context_len)


def build_optimizer(model, train_config, n_steps):
    optimizer = configure_optimizer(model, train_config.learning_rate)
    scheduler = WarmupCosineLR(optimizer,
                               warmup_steps=max(1, int(n_steps * train_config.warmup_ratio)),
                               total_steps=n_steps,
                               min_lr=train_config.learning_rate * train_config.min_lr_ratio)
    return optimizer, scheduler


def open_memmaps(train_config):
    train_fp = np.memmap(train_config.train_data_path, dtype=np.uint16, mode='r')
    val_fp = np.memmap(train_config.val_data_path, dtype=np.uint16, mode='r')
    return train_fp, val_fp


def train_step(model, optimizer, scheduler, x, y, grad_clip):
    """One optimizer step. Shared by train() and benchmark_step_time(), so the
    benchmark measures exactly what training does."""
    optimizer.zero_grad()
    pred = model(x)
    loss = F.cross_entropy(pred, y.view(-1))
    loss.backward()
    # Norm is the norm before clipping the gradients
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
    optimizer.step()
    scheduler.step()
    return loss.detach(), norm


def benchmark_step_time(config, train_config, device, n_steps=300, n_warmup_steps=30, logger=None):
    """Dry run: measure the average wall time of a single training step.

    Builds a fresh model from `config`, runs `n_warmup_steps` untimed steps
    (torch.compile + allocator warm-up), then times `n_steps` steps.
    Nothing is saved, no checkpoint is touched. Returns seconds per step.
    """
    logger = logger or get_logger(__name__)
    torch.manual_seed(train_config.seed)
    rng = np.random.default_rng(train_config.seed)
    train_fp, _ = open_memmaps(train_config)

    model = Model(config, device).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    optimizer, scheduler = build_optimizer(model, train_config, n_warmup_steps + n_steps)
    if train_config.compile:
        model = compile_model(model, device)
    logger.info(f'Benchmarking {num_params / 1e6:.2f}M params: '
                f'{n_warmup_steps} warm-up + {n_steps} timed steps...')

    def step():
        x, y = get_batch(train_fp, block_size=config.context_len,
                         batch_size=config.batch_size, device=device, rng=rng)
        train_step(model, optimizer, scheduler, x, y, train_config.grad_clip)

    for _ in range(n_warmup_steps):
        step()
    sync_device(device)
    start = time()
    for _ in range(n_steps):
        step()
    sync_device(device)
    step_time = (time() - start) / n_steps

    tok_per_sec = config.batch_size * config.context_len / step_time
    logger.info(f'Step time: {step_time:.4f}s ({step_time * 1000:.1f}ms) | tok/s {tok_per_sec:.0f}')

    # Free the device memory before the real run
    del model, optimizer, scheduler
    empty_device_cache(device)
    return step_time


def estimate_training_time(config, train_config, step_time, safety_factor=1.0, logger=None):
    """Rough wall-clock estimate of a full run, in hours.

    Includes the periodic evaluation (2 * n_eval_steps forward passes every
    eval_interval_steps, a forward pass costing ~1/3 of a training step).
    Sample generation and checkpoint saving are not included; use
    `safety_factor` to pad for them.
    """
    logger = logger or get_logger(__name__)
    num_params = count_params(config)
    n_steps = compute_n_steps(config, train_config, num_params)
    n_evals = n_steps // train_config.eval_interval_steps + 1
    train_s = n_steps * step_time
    eval_s = n_evals * 2 * train_config.n_eval_steps * step_time / 3
    total_h = (train_s + eval_s) * safety_factor / 3600
    logger.info(f'{num_params / 1e6:.2f}M params | {n_steps} steps | '
                f'{n_steps * config.batch_size * config.context_len / 1e6:.0f}M tokens')
    logger.info(f'Estimated time: train {train_s / 3600:.2f}h + eval {eval_s / 3600:.2f}h '
                f'(x{safety_factor}) = ~{total_h:.2f}h')
    return total_h


@dataclass
class TrainResult:
    model: nn.Module # possibly torch.compile'd
    config: Config
    tokenizer: Tokenizer
    checkpoint_path: Path
    start_step: int
    train_losses: np.ndarray # per step, index i -> global step start_step + i
    val_steps: list
    val_losses: list


def train(config, train_config, device, logger=None):
    """Full training run. Resumes from the checkpoint if one exists (and
    train_config.resume is set), saves a checkpoint whenever val loss improves."""
    logger = logger or get_logger(__name__)
    torch.manual_seed(train_config.seed)
    np.random.seed(train_config.seed)

    tokenizer = Tokenizer.load(train_config.tokenizer_path)
    if config.vocab_size != tokenizer.vocab_size:
        logger.info(f'Setting vocab_size to the tokenizer\'s {tokenizer.vocab_size}')
        config = replace(config, vocab_size=tokenizer.vocab_size)
    checkpoint_path = checkpoint_path_for(config, train_config)

    # If a checkpoint exists, we want to just continue the training
    state = None
    start_step = 0
    best_val_loss = float('inf')
    if train_config.resume and checkpoint_path.is_file():
        logger.info(f'Loading previous checkpoint {checkpoint_path}...')
        state = torch.load(checkpoint_path, map_location=device)
        # Rebuild through Config so checkpoints saved before a field existed (e.g. rotary)
        # get that field's default, instead of failing the comparison on the missing key
        if Config(**state['config']).dict() != config.dict():
            raise ValueError(f'Checkpoint config {state["config"]} does not match the requested '
                             f'config {config.dict()}. Use a different checkpoint_path or delete it.')
        start_step = state['step']
        best_val_loss = state['val_loss']
        logger.info(f'Checkpoint step: {start_step}')

    model = Model(config, device).to(device)
    num_params = sum(p.numel() for p in model.parameters())
    n_steps = compute_n_steps(config, train_config, num_params)
    if start_step >= n_steps:
        raise ValueError(f'Checkpoint is already at step {start_step}, but n_steps is {n_steps}. '
                         'Raise n_steps or delete the checkpoint to start over.')
    logger.info(f'{num_params / 1e6:.2f}M params | training steps {start_step} -> {n_steps}')

    optimizer, scheduler = build_optimizer(model, train_config, n_steps)
    if state is not None:
        # Older checkpoints were saved from the torch.compile'd model, whose keys carry an
        # '_orig_mod.' prefix. Strip it so they load into the plain model.
        model_state = {k.removeprefix('_orig_mod.'): v for k, v in state['model'].items()}
        model.load_state_dict(model_state)
        optimizer.load_state_dict(state['optimizer'])
        scheduler.load_state_dict(state['scheduler'])
        del state
    raw_model = model
    if train_config.compile:
        model = compile_model(model, device)

    train_fp, val_fp = open_memmaps(train_config)
    generator = Generator(config=config, model=model, tokenizer=tokenizer)

    # Throughput is measured over a window of steps between evals, not a single step.
    # The window is re-started lazily at the top of the loop, so the time spent
    # in evaluation, checkpointing and sampling is excluded from it.
    window_start = None
    # Per-step training loss, kept on the device so we never sync inside the loop.
    train_losses = torch.zeros(n_steps - start_step, device=device)
    # Val loss is only computed at eval steps (evaluate() already syncs), so plain lists are fine
    val_steps = []
    val_losses = []
    # Full loss history across resumes, saved to a JSON file next to the checkpoint at every eval.
    # On resume, drop anything recorded after the checkpoint's step: those steps get re-run.
    history = load_losses(checkpoint_path) if start_step > 0 else None
    if history is None:
        history = {'train_losses': [], 'eval_steps': [], 'eval_train_losses': [], 'val_losses': []}
    history['train_losses'] = history['train_losses'][:start_step]
    keep = [i for i, s in enumerate(history['eval_steps']) if s < start_step]
    for key in ('eval_steps', 'eval_train_losses', 'val_losses'):
        history[key] = [history[key][i] for i in keep]

    for step in range(start_step, n_steps):
        if window_start is None:
            sync_device(device)  # don't let leftover queued work leak into the window
            window_start = time()
            window_steps = 0
            window_tokens = 0
        x, y = get_batch(train_fp, block_size=config.context_len,
                         batch_size=config.batch_size, device=device)
        loss, norm = train_step(model, optimizer, scheduler, x, y, train_config.grad_clip)
        train_losses[step - start_step] = loss
        window_steps += 1
        # Accumulate as a device tensor - calling .item() here would force a sync every step
        window_tokens += (y != tokenizer.pad_id).sum()

        if step % train_config.eval_interval_steps == 0 or step == n_steps - 1:
            sync_device(device)
            elapsed = time() - window_start
            step_time = elapsed / window_steps
            tok_per_sec = window_tokens.item() / elapsed
            window_start = None  # next step starts a fresh window
            # Estimate train and val loss
            train_loss, val_loss = evaluate(model, config, train_fp, val_fp,
                                            n_eval_steps=train_config.n_eval_steps, device=device)
            val_steps.append(step)
            val_losses.append(float(val_loss))
            # evaluate() has already synced, so copying the losses so far to the CPU is cheap.
            # Saved at every eval (not only on improvement), so the history covers the whole run.
            history['train_losses'] = (history['train_losses'][:start_step]
                                       + train_losses[:step - start_step + 1].tolist())
            history['eval_steps'].append(step)
            history['eval_train_losses'].append(float(train_loss))
            history['val_losses'].append(float(val_loss))
            save_losses(checkpoint_path, history)
            logger.info(f'Step {step} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} | '
                        f'grad norm {norm.item():.4f} | step time {step_time * 1000:.1f}ms | '
                        f'tok/s {tok_per_sec:.0f}')
            # Save checkpoint if the model is better
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                obj = {
                    # Save the uncompiled module's weights so keys don't get the '_orig_mod.' prefix
                    'model': raw_model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'config': config.dict(),
                    'tokenizer_path': str(train_config.tokenizer_path),
                    'step': step + 1,
                    'train_loss': train_loss,
                    'val_loss': val_loss
                }
                logger.info(f'Saving checkpoint to {checkpoint_path}')
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(obj, checkpoint_path)
            # Generate a few samples
            for _ in range(train_config.num_samples):
                sample = generator.generate(train_config.sample_prompt,
                                            max_len=train_config.sample_max_len, device=device)
                print('===', sample)
            # While we're here we can also refresh the memmaps. Prolonged use of the same
            # memmap can lead to memory increasing.
            del train_fp, val_fp
            train_fp, val_fp = open_memmaps(train_config)

    return TrainResult(
        model=model,
        config=config,
        tokenizer=tokenizer,
        checkpoint_path=checkpoint_path,
        start_step=start_step,
        # Single transfer to the CPU once training is done
        train_losses=train_losses.cpu().numpy(),
        val_steps=val_steps,
        val_losses=val_losses,
    )


def naive_to_fused_state_dict(naive_state, config):
    """Convert a NaiveMHA model state dict into the FusedMHA layout. Same function, different keys
    (checked in notebooks/mha_fused.ipynb):
    - per-head query/key/value weights, each (head_size, C), are stacked into one qkv weight (3C, C),
      ordered [all query heads, all key heads, all value heads], so FusedMHA's split/view gives
      each head its own slice
    - the per-head causal masks become one mask per layer
    Everything outside attention keeps its key."""
    fused_state = {k: v for k, v in naive_state.items() if '.mha.heads.' not in k}
    for b in range(config.n_layers):
        prefix = f'blocks.{b}.mha'
        qkv = []
        for name in ('query', 'key', 'value'):
            qkv.extend(naive_state[f'{prefix}.heads.{h}.{name}.weight'] for h in range(config.n_heads))
        fused_state[f'{prefix}.qkv.weight'] = torch.cat(qkv, dim=0)
        # Derived from the config, so take it from any head instead of rebuilding it
        fused_state[f'{prefix}.mask'] = naive_state[f'{prefix}.heads.0.mask']
    return fused_state


def load_model_from_checkpoint(checkpoint_path, device, tokenizer_path=None, fused_attention=None):
    """Load a (non-compiled) model in eval mode from a checkpoint.
    fused_attention: None keeps the checkpoint's attention. True loads a naive checkpoint into a
    FusedMHA model (e.g. to use the KV cache), converting its weights with naive_to_fused_state_dict.
    Returns (model, config, tokenizer)."""
    state = torch.load(checkpoint_path, map_location=device)
    config = Config(**state['config'])
    model_state = {k.removeprefix('_orig_mod.'): v for k, v in state['model'].items()}
    if fused_attention is not None and fused_attention != config.fused_attention:
        if not fused_attention:
            raise ValueError('Converting a fused checkpoint to naive attention is not supported')
        model_state = naive_to_fused_state_dict(model_state, config)
        config = replace(config, fused_attention=True)
    tokenizer = Tokenizer.load(tokenizer_path or TrainConfig.tokenizer_path)
    model = Model(config, device).to(device)
    model.load_state_dict(model_state)
    model.eval()
    return model, config, tokenizer
