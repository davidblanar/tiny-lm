from dataclasses import dataclass, replace
from pathlib import Path
from time import time
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from src.logger import get_logger
from src.tokenizer.tokenizer import Tokenizer
from src.training.checkpoint import checkpoint_path_for, load_losses, save_losses
from src.training.compile import compile_model
from src.training.config import Config
from src.training.data import get_batch, open_memmaps
from src.training.device import sync_device, empty_device_cache
from src.training.generate import Generator
from src.training.model import Model
from src.training.optim import build_optimizer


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
    if scheduler is not None:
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
