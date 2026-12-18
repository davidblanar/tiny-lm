from pathlib import Path

import torch
from torch import nn

from src.training.checkpoint import load_model_from_checkpoint
from src.training.config import DATA_DIR


class LoRALinear(nn.Module):
    """
    Low Rank Approximation Module.
    Wraps a base linear layer with weights W, freezes it and computes Wx + BAx.
    """
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        self.alpha = alpha
        self.A = nn.Linear(base.in_features, rank, bias=False)
        self.B = nn.Linear(rank, base.out_features, bias=False)
        nn.init.normal_(self.A.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.B.weight, 0.0)

    def forward(self, x):
        return self.base(x) + (self.alpha / self.rank) * self.B(self.A(x))


class LoRALinearQV(nn.Module):
    """
    LoRA on the query and value projections of a fused qkv layer (FusedMHA.qkv), as in the LoRA paper.
    Wraps the base layer with weights W = [W_q; W_k; W_v] (each C x C, stacked into 3C x C), freezes it
    and computes Wx + [B_q A_q x, 0, B_v A_v x]: the q and v outputs each get their own low-rank update,
    and the k output is left unchanged.
    The outputs are laid out [q, k, v] along the last dim, the same order FusedMHA's qkv.split(C) expects.
    """
    def __init__(self, base, rank, alpha):
        super().__init__()
        assert base.out_features % 3 == 0, 'Expected a fused qkv layer with 3 * C outputs'
        self.base = base
        self.base.requires_grad_(False)
        self.rank = rank
        self.alpha = alpha

        self.A_q = nn.Linear(base.in_features, rank, bias=False)
        self.B_q = nn.Linear(rank, base.out_features // 3, bias=False)
        self.A_v = nn.Linear(base.in_features, rank, bias=False)
        self.B_v = nn.Linear(rank, base.out_features // 3, bias=False)
        nn.init.normal_(self.A_q.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.A_v.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.B_q.weight, 0.0)
        nn.init.constant_(self.B_v.weight, 0.0)

    def forward(self, x):
        out_q = self.B_q(self.A_q(x))
        out_v = self.B_v(self.A_v(x))
        # K gets no update. The zeros are made per call, so they follow the input's batch size,
        # sequence length, device and dtype.
        out_k = torch.zeros_like(out_q)
        out = torch.concat([out_q, out_k, out_v], dim=-1)
        return self.base(x) + (self.alpha / self.rank) * out

    @torch.no_grad
    def get_merged_layer(self):
        """Fold the adapters into the base weight: a plain nn.Linear with W' = W + (alpha/rank) * [B_q A_q; 0; B_v A_v]"""
        assert self.base.bias is None, 'Merging assumes a qkv layer without bias'
        delta_Wq = (self.alpha / self.rank) * self.B_q.weight @ self.A_q.weight
        delta_Wv = (self.alpha / self.rank) * self.B_v.weight @ self.A_v.weight
        delta_Wk = torch.zeros_like(delta_Wq)
        delta_W = torch.concat([delta_Wq, delta_Wk, delta_Wv], dim=0)
        layer = nn.Linear(in_features=self.base.in_features, out_features=self.base.out_features, bias=False,
                          device=self.base.weight.device, dtype=self.base.weight.dtype)
        layer.weight.copy_(self.base.weight + delta_W)
        layer.requires_grad_(False)
        return layer


def inject_lora_qv(model, rank, alpha):
    """Freeze the model and wrap every block's fused qkv layer in LoRALinearQV. Changes the model in place.
    The new adapters are created on the CPU: move the model to its device afterwards."""
    model.requires_grad_(False)
    for block in model.blocks:
        block.mha.qkv = LoRALinearQV(block.mha.qkv, rank=rank, alpha=alpha)
    return model


def lora_state_dict(model):
    """Only the adapter weights of a LoRA-injected model, as CPU copies: {name: tensor}.
    Taken from the LoRA modules rather than from requires_grad, so it doesn't depend on what is frozen.
    Works on a compiled model too: the '_orig_mod.' prefix is stripped."""
    adapters = {}
    for module_name, module in model.named_modules():
        if not isinstance(module, (LoRALinear, LoRALinearQV)):
            continue
        for param_name, param in module.named_parameters():
            if param_name.startswith('base.'):
                continue
            name = f'{module_name}.{param_name}'.removeprefix('_orig_mod.')
            adapters[name] = param.detach().cpu().clone()
    return adapters


def save_lora_adapters(model, path, rank, alpha, base_checkpoint_path, **extra):
    """Save only the adapters, with what's needed to rebuild the model: rank, alpha and the base checkpoint.
    The base path is stored relative to DATA_DIR when it's inside it, so the file doesn't depend on the
    current directory. extra: anything else worth keeping (step, val_loss, ...)."""
    base_checkpoint_path = Path(base_checkpoint_path).resolve()
    if base_checkpoint_path.is_relative_to(DATA_DIR.resolve()):
        base_checkpoint_path = base_checkpoint_path.relative_to(DATA_DIR.resolve())
    torch.save({
        'adapters': lora_state_dict(model),
        'variant': 'qv',
        'rank': rank,
        'alpha': alpha,
        'base_checkpoint': str(base_checkpoint_path),
        **extra,
    }, path)


def load_lora_model(path, device):
    """Rebuild a LoRA model from an adapter file: load its base checkpoint (as FusedMHA), inject LoRALinearQV
    with the saved rank and alpha, and load the adapters. Returns (model, config, tokenizer, state), in eval mode.
    Raises if any adapter is missing from the file or the file has keys the model doesn't know, because
    load_state_dict(strict=False) would otherwise skip them silently and leave B = 0 (= the base model)."""
    state = torch.load(path, map_location='cpu')
    assert state['variant'] == 'qv', f"Unsupported LoRA variant {state['variant']!r}"
    base_checkpoint_path = Path(state['base_checkpoint'])
    if not base_checkpoint_path.is_absolute():
        base_checkpoint_path = DATA_DIR / base_checkpoint_path
    model, config, tokenizer = load_model_from_checkpoint(base_checkpoint_path, device, fused_attention=True)
    inject_lora_qv(model, state['rank'], state['alpha'])
    result = model.load_state_dict(state['adapters'], strict=False)
    if result.unexpected_keys:
        raise ValueError(f'Adapter file has keys the model does not: {result.unexpected_keys}')
    missing_adapters = [k for k in result.missing_keys if k in lora_state_dict(model)]
    if missing_adapters:
        raise ValueError(f'Adapters missing from the file: {missing_adapters}')
    model = model.to(device)
    model.eval()
    return model, config, tokenizer, state
