from dataclasses import dataclass, asdict
from pathlib import Path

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
