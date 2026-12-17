import torch
from torch import nn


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
