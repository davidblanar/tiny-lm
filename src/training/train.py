from dataclasses import dataclass, asdict
import math
import torch
from torch import nn
import torch.nn.functional as F

from src.training.data import get_batch


@dataclass
class Config:
    vocab_size: int = 4096
    context_len: int = 256
    n_layers: int = 6
    n_heads: int = 6
    embed_dim: int = 384
    batch_size: int = 64
    dropout: float = 0.0
    weight_decay: float = 0.1

    def dict(self):
        return asdict(self)


class Attention(nn.Module):
    """Scaled dot-product attention"""
    def __init__(self, config):
        super().__init__()
        self.config = config
        head_size = config.embed_dim // config.n_heads
        self.key = nn.Linear(config.embed_dim, head_size, bias=False)
        self.query = nn.Linear(config.embed_dim, head_size, bias=False)
        self.value = nn.Linear(config.embed_dim, head_size, bias=False)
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
    def __init__(self, config, device):
        super().__init__()
        self.config = config
        self.device = device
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
        pos_emb = self.pos_embed(torch.arange(T).to(self.device)) # (T, embed_dim)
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