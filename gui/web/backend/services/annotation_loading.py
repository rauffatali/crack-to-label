"""Process-level admission shared by annotation model loaders."""

from threading import BoundedSemaphore

LOAD_SLOT = BoundedSemaphore(1)
MIB = 1 << 20


def registered_budget(checkpoint_bytes):
    # Account for the serialized copy, FP32 tensors, initialization and allocator headroom.
    return (512 * MIB + 16 * checkpoint_bytes, 384 * MIB + 12 * checkpoint_bytes)


def available_memory(device):
    import psutil

    host = psutil.virtual_memory().available
    if device != "cuda":
        return host, None
    import torch

    if not torch.cuda.is_available():
        return host, 0
    free, _ = torch.cuda.mem_get_info()
    return host, free
