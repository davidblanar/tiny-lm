import torch


def compile_model(model, device):
    """torch.compile, with a workaround for the MPS (Metal) backend.

    Metal kernels can bind at most 31 buffers. Without a cap, Inductor fuses ops
    into kernels with more inputs than that on bigger models (e.g. 8 layers x 8
    heads), and the generated kernel fails to compile with
    "no 'buffer' resource location available". 24 leaves headroom for the outputs
    and the error buffer Inductor adds to every kernel.
    """
    if device.type == 'mps':
        torch._inductor.config.max_fusion_unique_io_buffers = 24
    return torch.compile(model)
