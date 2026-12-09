"""Device-neutral helpers for the accelerator backends BloomBee can run on.

Supported accelerator device types are ``cuda`` (NVIDIA CUDA and AMD ROCm builds of PyTorch) and ``mps``
(Apple Silicon). Everything else is treated as CPU. The helpers never raise on a backend that is absent, so
callers do not need ``torch.cuda.is_available()`` guards.
"""

import contextlib
from typing import Optional, Union

import torch

DeviceLike = Union[torch.device, str, int, None]

ACCELERATOR_TYPES = ("cuda", "mps")


def mps_available() -> bool:
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def default_device_type() -> str:
    """Best available device type on this machine: ``cuda``, ``mps`` or ``cpu``."""
    if torch.cuda.is_available():
        return "cuda"
    if mps_available():
        return "mps"
    return "cpu"


def _device_type(device: DeviceLike) -> str:
    if device is None:
        return default_device_type()
    if isinstance(device, int):
        return "cuda"
    return torch.device(device).type


def is_accelerator_device(device: DeviceLike) -> bool:
    return _device_type(device) in ACCELERATOR_TYPES


def is_accelerator_tensor(tensor: torch.Tensor) -> bool:
    """True for tensors living on CUDA/ROCm or MPS (a replacement for ``tensor.is_cuda``)."""
    return tensor.device.type in ACCELERATOR_TYPES


def synchronize(device: DeviceLike = None) -> None:
    """Wait for all queued work on ``device`` (default: the best available accelerator). No-op on CPU."""
    device_type = _device_type(device)
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device if device is not None and not isinstance(device, str) else None)
    elif device_type == "mps" and mps_available():
        torch.mps.synchronize()


def empty_cache(device: DeviceLike = None) -> None:
    device_type = _device_type(device)
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device_type == "mps" and mps_available():
        torch.mps.empty_cache()


def memory_allocated(device: DeviceLike = None) -> int:
    """Bytes currently allocated by tensors on ``device`` (0 on CPU)."""
    device_type = _device_type(device)
    if device_type == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.memory_allocated(device))
    if device_type == "mps" and mps_available():
        return int(torch.mps.current_allocated_memory())
    return 0


def make_stream(device: DeviceLike = None) -> Optional["torch.cuda.Stream"]:
    """A side stream for overlapping copies with compute, or ``None`` where streams do not exist (CPU, MPS)."""
    if _device_type(device) == "cuda" and torch.cuda.is_available():
        return torch.cuda.Stream()
    return None


def stream_context(stream: Optional["torch.cuda.Stream"]):
    """Context manager that runs under ``stream``; a no-op context when ``stream`` is None."""
    if stream is None:
        return contextlib.nullcontext()
    return torch.cuda.stream(stream)
