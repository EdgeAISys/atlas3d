"""CUDA context initialization helper shared by the GPU evaluation entry points."""

from typing import List


def _early_cuda_pin(backend: str, device_mode: str) -> List[object]:
    if backend != "real":
        return []
    import torch

    if not torch.cuda.is_available():
        return []
    n_vis = torch.cuda.device_count()
    n_pin = min(n_vis, 2) if device_mode == "balanced_2gpu" else 1
    pins: List[object] = []
    for d in range(n_pin):
        torch.cuda.set_device(d)
        pins.append(torch.empty((1,), device=f"cuda:{d}"))
    torch.cuda.set_device(0)
    return pins
