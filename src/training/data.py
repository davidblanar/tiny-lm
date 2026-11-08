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
