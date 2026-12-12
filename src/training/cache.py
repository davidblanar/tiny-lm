import torch


class LayerCache:
    """Keys and values of one layer, each (batch_size, n_heads, context_len, head_size)."""
    def __init__(self, shape, device, dtype):
        self.k = torch.zeros(shape, device=device, dtype=dtype)
        self.v = torch.zeros(shape, device=device, dtype=dtype)


class KVCache:
    def __init__(self, config, batch_size, device, dtype):
        self.config = config
        self.batch_size = batch_size
        self.device = device
        self.dtype = dtype
        self.head_size = config.embed_dim // config.n_heads
        shape = (batch_size, config.n_heads, config.context_len, self.head_size)
        # One LayerCache per layer. cache[i] is what layer i's attention reads and writes.
        self.layers = [LayerCache(shape, device, dtype) for _ in range(config.n_layers)]
        # How many positions are filled. Shared by all layers, advanced by Model.forward.
        self.pos = 0

    def __getitem__(self, i):
        return self.layers[i]
