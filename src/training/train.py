from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.training.data import get_batch
from src.tokenizer.tokenizer import Tokenizer


@dataclass
class Config:
    vocab_size: int = 4096
    context_len: int = 256
    n_layers: int = 6
    n_heads: int = 6
    embed_dim: int = 384
    batch_size: int = 64
    dropout: float = 0.0


class Attention(nn.Module):
    """Scaled dot-product attention"""
    def __init__(self, config):
        super().__init__()
        head_size = config.embed_dim // config.n_heads
        self.key = nn.Linear(config.embed_dim, head_size)
        self.query = nn.Linear(config.embed_dim, head_size)
        self.value = nn.Linear(config.embed_dim, head_size)
        self.dropout = nn.Dropout(config.dropout)

        nn.init.normal_(self.key.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.query.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.value.weight, mean=0.0, std=0.02)

        self.scale_factor = torch.sqrt(torch.tensor(head_size))
        self.register_buffer('mask', torch.ones((config.context_len, config.context_len)).tril())

    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x)
        q = self.query(x)
        v = self.value(x)
        out = q @ k.transpose(-2, -1) / self.scale_factor
        # Slice the mask to [:T, :T], otherwise this breaks when a shorter
        # input than context_len is fed in, such as during generation.
        out = out.masked_fill(self.mask[:T, :T] == 0, float('-inf'))
        out = F.softmax(out, dim=-1)
        out = self.dropout(out)
        out = out @ v
        return out


class MHA(nn.Module):
    """Multi-head attention"""
    def __init__(self, config):
        super().__init__()
        self.heads = nn.ModuleList([Attention(config) for _ in range(config.n_heads)])
        self.proj = nn.Linear(config.embed_dim, config.embed_dim)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        out = [head(x) for head in self.heads]
        out = torch.concat(out, dim=-1)
        out = self.proj(out)
        out = self.dropout(out)
        return out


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
            nn.GELU(),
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
        self.mha = MHA(config)
        self.ln1 = nn.LayerNorm(config.embed_dim)
        self.ffn = FFN(config)
        self.ln2 = nn.LayerNorm(config.embed_dim)

    def forward(self, x):
        # This is a GPT-2 style pre-norm. The original AIAYN paper uses post-norm.
        x = x + self.mha(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class Model(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tok_embed = nn.Embedding(config.vocab_size, config.embed_dim)
        self.pos_embed = nn.Embedding(config.context_len, config.embed_dim)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        self.ln = nn.LayerNorm(config.embed_dim)
        # Init weights to N(0, 0.02). This helps bring the initial loss of the untrained
        # model down, so we don't spend hundreds of iterations just fighting
        # the randomly initialized weights. Also applied to linear layers.
        nn.init.normal_(self.tok_embed.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_embed.weight, mean=0.0, std=0.02)

    def forward(self, x):
        B, T = x.shape
        pos_emb = self.pos_embed(torch.arange(T)) # (T, embed_dim)
        tok_emb = self.tok_embed(x) # (B, T, embed_dim)
        out = pos_emb + tok_emb # (T, embed_dim) + (B, T, embed_dim) = (B, T, embed_dim) (broadcasting)
        for block in self.blocks:
            out = block(out) # (B, T, embed_dim)
        # Weight tying - token embedding weights are reused
        out = self.ln(out)
        logits = out @ self.tok_embed.weight.T # (B, T, vocab_size)
        B, T, C = logits.shape
        logits = logits.view(B * T, C)
        return logits


torch.manual_seed(42)
np.random.seed(42)

tokenizer = Tokenizer.load('../data/tokenizer/tokenizer.json')
config = Config(vocab_size=tokenizer.vocab_size)
device = torch.device('cpu')
