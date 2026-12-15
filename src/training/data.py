from pathlib import Path

import numpy as np
import torch


def get_batch(fp, block_size, batch_size, device=None, rng=None):
    if rng is not None:
        idx = rng.integers(low=0, high=fp.shape[0] - block_size, size=batch_size)
    else:
        idx = np.random.randint(low=0, high=fp.shape[0] - block_size, size=batch_size)
    x = np.stack([fp[i:i + block_size] for i in idx])
    y = np.stack([fp[i + 1:i + block_size + 1] for i in idx])
    x = torch.from_numpy(x).to(torch.int64)
    y = torch.from_numpy(y).to(torch.int64)
    if device is not None:
        x = x.to(device)
        y = y.to(device)
    return x, y


def load_finetune_split(data_dir, split):
    """
    Loads the fine-tuning data for a split ('train' or 'val') as read-only memmaps:
    tokens (all examples concatenated), offsets (example n is tokens[offsets[n]:offsets[n+1]])
    and story starts (position of <|story|> in each example, relative to its start).
    """
    data_dir = Path(data_dir)
    tok = np.memmap(data_dir / f'{split}_data_ft_tok.dat', mode='r', dtype=np.uint16)
    ofs = np.memmap(data_dir / f'{split}_data_ft_ofs.dat', mode='r', dtype=np.int64)
    st = np.memmap(data_dir / f'{split}_data_ft_st.dat', mode='r', dtype=np.int64)
    assert len(ofs) == len(st) + 1 and ofs[-1] == len(tok), f'Inconsistent fine-tuning data for split {split}'
    return tok, ofs, st


class Sampler:
    """
    Yields padded (x, y) fine-tuning batches of shape (batch_size, T), one epoch per iteration.
    T is the longest input in the batch rounded up to nearest_multiple and capped at max_batch_len.
    Inputs are right-padded with pad_id. Targets are ignore_index everywhere except the story and
    <|endoftext|>, so the prompt and padding don't contribute to the loss.
    The last partial batch of each epoch is dropped.
    """
    def __init__(self, fp_tok, fp_ofs, fp_st, shuffle, batch_size, max_batch_len, pad_id,
                 ignore_index=-100, nearest_multiple=128, seed=None, device=None):
        self.fp_tok = fp_tok
        self.fp_ofs = fp_ofs
        self.fp_st = fp_st
        self.sample_lens = np.diff(fp_ofs)
        self.shuffle = shuffle
        self.batch_size = batch_size
        self.max_batch_len = max_batch_len # Max input length T, i.e. the context length
        self.pad_id = pad_id
        self.ignore_index = ignore_index
        self.nearest_multiple = nearest_multiple
        self.rng = np.random.default_rng(seed)
        self.device = device
        self.n_samples = len(fp_ofs) - 1
        self.n_batches = self.n_samples // batch_size

    def __len__(self):
        # Number of batches per epoch
        return self.n_batches

    def __iter__(self):
        # Iterating once = one epoch. Reshuffle at the start of every epoch so each one
        # visits the examples in a different order.
        order = self.rng.permutation(self.n_samples) if self.shuffle else np.arange(self.n_samples)
        for b in range(self.n_batches):
            idx = order[b * self.batch_size:(b + 1) * self.batch_size]
            idx_start, idx_end, target_start = self.fp_ofs[idx], self.fp_ofs[idx + 1], self.fp_st[idx]
            # Find the input length of the longest item in the current batch. We will pad the rest
            # to the same length since torch tensors must be rectangular.
            # A sample of length L gives L - 1 inputs and L - 1 shifted targets.
            max_len_batch = np.max(self.sample_lens[idx]) - 1
            # Round up to a multiple so that we get a few different shapes of tensors.
            # Too many would force torch.compile to recompile all the time, slowing us down.
            max_len_batch = int(np.ceil(max_len_batch / self.nearest_multiple) * self.nearest_multiple)
            # Guard against rounding up above the max length (in our case the context length).
            max_len_batch = min(max_len_batch, self.max_batch_len)
            xs, ys = [], []
            for j in range(self.batch_size):
                sample = self.fp_tok[idx_start[j]:idx_end[j]]
                sample = sample.astype(np.int64)
                sample_len = sample.shape[0]
                sample_target_start = target_start[j]
                # Pad to max_len_batch + 1 so that after the shift both x and y are max_len_batch long
                pad_len = max_len_batch + 1 - sample_len
                sample = np.pad(sample, pad_width=(0, pad_len), constant_values=self.pad_id)
                x, y = sample[:-1], np.copy(sample[1:])
                # Mask out the prompt and <|story|> tokens, and padding at the end.
                # We don't want those to contribute to the loss.
                # Use ignore_index=-100 because that's the cross_entropy's default ignore_index and
                # it can't be confused with a valid token ID.
                y[:sample_target_start] = self.ignore_index
                # y[t] is sample[t + 1], so the real targets end at sample_len - 1
                y[sample_len - 1:] = self.ignore_index
                xs.append(x)
                ys.append(y)
            xs = np.stack(xs)
            ys = np.stack(ys)
            xs = torch.from_numpy(xs).to(torch.int64)
            ys = torch.from_numpy(ys).to(torch.int64)
            if self.device is not None:
                xs = xs.to(self.device)
                ys = ys.to(self.device)
            yield xs, ys


def open_memmaps(train_config):
    train_fp = np.memmap(train_config.train_data_path, dtype=np.uint16, mode='r')
    val_fp = np.memmap(train_config.val_data_path, dtype=np.uint16, mode='r')
    return train_fp, val_fp
