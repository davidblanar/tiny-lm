import torch
import torch.nn.functional as F

from src.training.cache import KVCache
from src.training.compile import compile_model


class Generator:
    def __init__(self, config, model, tokenizer, compile_decode=True):
        self.config = config
        self.model = model
        self.tokenizer = tokenizer
        # Whether to torch.compile the decoding step (only used with the KV cache). Compiled once, on first use.
        self.compile_decode = compile_decode
        self._decode = None

    def _decode_step(self, model):
        """Model.decode, compiled on first use if compile_decode is set"""
        if self._decode is None:
            if self.compile_decode:
                param = next(model.parameters())
                # Model.decode has fixed shapes, so this compiles once and is reused for every step and every call
                self._decode = compile_model(model.decode, param.device)
            else:
                self._decode = model.decode
        return self._decode

    def generate(self, input_, max_len=None, device=None, top_k=None, temperature=1.0, top_p=None):
        assert temperature >= 0, "Temperature must be >= 0"
        assert not (top_k is not None and top_p is not None), "Only one of top-k or top-p sampling can be selected"
        if top_p is not None:
            assert 0 <= top_p <= 1, "top-p must be on the interval [0, 1]"
        tokens = self.tokenizer.encode(input_)
        tokens = torch.tensor(tokens).view(1, len(tokens))
        if device is not None:
            tokens = tokens.to(device)
        # The KV cache is only supported with fused attention. Naive models re-run the whole window every step.
        use_cache = self.config.fused_attention
        # During training self.model is torch.compile'd. Prefill inputs change length from call to call,
        # which would make it recompile over and over, so the cache path uses the plain model underneath
        # (_orig_mod). The decoding step is compiled separately, see _decode_step().
        model = getattr(self.model, '_orig_mod', self.model)
        cache = None
        # Position of the next token, as a tensor for Model.decode. Kept in step with cache.pos.
        pos = None
        with torch.no_grad():
            while True:
                if not use_cache:
                    # We only keep the last context_len tokens, re-cropped every step
                    # so the model sees the tokens it has generated so far.
                    cropped = tokens[:, -self.config.context_len:]
                    logits = self.model(cropped)
                elif cache is None or cache.pos == self.config.context_len:
                    # Prefill: run the prompt through once to fill the cache.
                    # The cache can't slide like the window above: once the oldest token drops out,
                    # every cached position is off by one (learned positions), and the deeper layers' keys
                    # and values still carry information from the dropped token. So when the cache is full,
                    # we start a new one from the last half of the window and keep decoding from there.
                    # This costs one full forward pass every context_len // 2 tokens.
                    keep = self.config.context_len if cache is None else self.config.context_len // 2
                    param = next(model.parameters())
                    cache = KVCache(self.config, batch_size=1, device=param.device, dtype=param.dtype)
                    logits = model(tokens[:, -keep:], cache=cache)
                    pos = torch.tensor([cache.pos], device=param.device)
                else:
                    # Decode: only the newest token goes through the model, everything before it is cached
                    logits = self._decode_step(model)(tokens[:, -1:], cache, pos)
                    # Model.decode doesn't advance the position, so we do it here. pos is updated
                    # in place on the device, so this doesn't wait for the GPU.
                    pos += 1
                    cache.pos += 1
                # We only want to focus on the last prediction in the sequence.
                # This gives us the probabilities of what comes next after the current
                # sequence end.
                logits = logits[-1, :]
                # Apply temperature
                if temperature == 0:
                    top_k = 1
                else:
                    logits = logits / temperature
                if top_k is not None:
                    top_values, top_indices = torch.topk(logits, k=top_k, dim=-1)
                    probs = F.softmax(top_values, dim=-1)
                    idx = torch.multinomial(probs, num_samples=1)
                    idx = top_indices[idx].view(1, 1)
                else:
                    probs = F.softmax(logits, dim=-1)
                    if top_p is not None:
                        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
                        cumprobs = torch.cumsum(sorted_probs, dim=-1)
                        # Drop a token if the tokens ranked above it already reach top_p.
                        # The top token always has 0 mass ahead of it, so it is always kept.
                        sorted_probs[cumprobs - sorted_probs > top_p] = 0.
                        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1)
                        choice = torch.multinomial(sorted_probs, num_samples=1)
                        idx = sorted_idx[choice].view(1, 1)
                    else:
                        idx = torch.multinomial(probs, num_samples=1).view(1, 1)
                tokens = torch.cat([tokens, idx], dim=-1)
                if idx.item() == self.tokenizer.eot_id or (max_len is not None and tokens.shape[1] >= max_len):
                    # We've hit the <|endoftext|> token or the length limit
                    break
        tokens = tokens.view(tokens.shape[1]).tolist()
        out = self.tokenizer.decode(tokens)
        return out
