from dataclasses import asdict

import torch
from torch import nn
import torch.nn.functional as F

from src.training.config import Config
from src.training.model import Model


class QuantLinear(nn.Module):
    """
    Weight-only quantized replacement for an nn.Linear: the weight is stored as integers q plus float scales,
    w ~ q * scale. Activations and the bias stay in float.

    granularity decides how many weights share one scale:
    - 'tensor': one scale for the whole matrix
    - 'channel': one per output row (the default)
    - 'group': one per group_size consecutive input columns within each row
    min_q/max_q set the integer range, e.g. -7..7 for 4 bits. q is always stored as int8, so fewer bits
    simulate the precision loss but don't save memory.
    """
    def __init__(self, linear, min=1e-6, min_q=-127, max_q=127, granularity='channel', group_size=None):
        super().__init__()
        assert granularity in ('tensor', 'channel', 'group'), granularity
        if granularity == 'group':
            assert group_size is not None and linear.in_features % group_size == 0, \
                f'group_size must divide in_features ({linear.in_features}), got {group_size}'
        self.min = min
        self.min_q = min_q
        self.max_q = max_q
        self.granularity = granularity
        self.group_size = group_size
        scale, q = self._quantize(linear.weight.detach())
        self.register_buffer('scale', scale)
        self.register_buffer('q', q)
        self.register_buffer('bias', linear.bias.detach().clone() if linear.bias is not None else None)

    def _quantize(self, w):
        out_features, in_features = w.shape
        if self.granularity == 'group':
            # (out, in) -> (out, n_groups, group_size), so each group gets its own max
            w = w.view(out_features, in_features // self.group_size, self.group_size)
        if self.granularity == 'tensor':
            scale = w.abs().max().view(1, 1) / self.max_q # (1, 1)
        else:
            scale = w.abs().amax(dim=-1, keepdim=True) / self.max_q # (out, 1) or (out, n_groups, 1)
        scale = torch.clamp(scale, min=self.min)
        q = torch.clamp(torch.round(w / scale), min=self.min_q, max=self.max_q).type(torch.int8)
        return scale, q.view(out_features, in_features)

    def dequantized_weight(self):
        if self.granularity == 'group':
            out_features, in_features = self.q.shape
            q = self.q.view(out_features, -1, self.group_size)
            return (q * self.scale).view(out_features, in_features)
        return self.q * self.scale

    def forward(self, x, dequantize=False):
        if dequantize or self.granularity == 'group':
            # Group scales vary along the input dim, so they can't be pulled out of the dot product
            return F.linear(x, self.dequantized_weight().to(x.dtype), self.bias)
        # One scale per output (or one overall): y_i = s_i * (q_i . x)
        out = self.scale.view(-1) * F.linear(x, self.q.to(x.dtype))
        if self.bias is not None:
            out += self.bias
        return out

    def extra_repr(self):
        bits = (self.max_q - self.min_q + 1).bit_length()
        group = f', group_size={self.group_size}' if self.granularity == 'group' else ''
        return f'{self.q.shape[1]} -> {self.q.shape[0]}, {bits} bits, {self.granularity}{group}'


def quantize_model(model, filter=None, **quant_kwargs):
    """Replace every nn.Linear in the model with a QuantLinear, in place. Returns the model.
    filter: optional function of the layer name (e.g. 'blocks.0.mha.qkv') -> bool; only layers where it
    returns True are quantized. quant_kwargs are passed to QuantLinear."""
    targets = [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and (filter is None or filter(name))
    ]
    for name, linear_layer in targets:
        if "." in name:
            parent_name, attr_name = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
        else:
            parent = model
            attr_name = name

        setattr(parent, attr_name, QuantLinear(linear_layer, **quant_kwargs))
    # targets is local, so the original Linears (and their fp32 weights) are freed when this returns
    return model


def save_quantized(model, config, path, quant_kwargs=None, **extra):
    """Save a model quantized by quantize_model (all Linears, no filter) with the config and the QuantLinear
    settings, which load_quantized needs to rebuild buffers of the right shapes."""
    torch.save({'config': asdict(config), 'model': model.state_dict(), 'quant': quant_kwargs or {}, **extra}, path)


def load_quantized(path, device):
    """Rebuild a quantized model: same structure first, then the saved weights. Returns (model, config), in eval mode."""
    state = torch.load(path, map_location=device)
    config = Config(**state['config'])
    model = quantize_model(Model(config, device).to(device), **state.get('quant', {}))
    # strict (the default): fails on any missing or unexpected key, e.g. a leftover fp32 Linear weight
    model.load_state_dict(state['model'])
    model.eval()
    return model, config
