from dataclasses import replace
import json
from pathlib import Path
import torch

from src.tokenizer.tokenizer import Tokenizer
from src.training.config import DATA_DIR, Config, TrainConfig
from src.training.model import Model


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
