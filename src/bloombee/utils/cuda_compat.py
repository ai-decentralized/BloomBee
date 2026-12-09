from __future__ import annotations

import os
import re
import subprocess
from typing import Optional, Tuple, Union

import torch


def is_rocm() -> bool:
    """True when PyTorch is a ROCm/HIP build (it still exposes the `torch.cuda` API and the "cuda" device name)."""
    return getattr(torch.version, "hip", None) is not None


def get_gpu_backend() -> str:
    """Return one of "cuda", "rocm", "mps" or "cpu" for the accelerator PyTorch can actually use."""
    if torch.cuda.is_available():
        return "rocm" if is_rocm() else "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def get_device_memory_used_bytes(device: Union[torch.device, int, None] = None) -> int:
    """Device-wide used memory (all processes), the vendor-neutral replacement for NVML's `memory.used`."""
    free, total = torch.cuda.mem_get_info(device)
    return total - free


def cuda_graphs_enabled() -> bool:
    """CUDA/HIP graphs can be turned off with BLOOMBEE_DISABLE_CUDA_GRAPHS=1 (e.g. to debug a ROCm build)."""
    return os.environ.get("BLOOMBEE_DISABLE_CUDA_GRAPHS", "0").lower() not in ("1", "true", "yes")


def _run_amd_smi() -> Optional[str]:
    for command in (("amd-smi", "list"), ("rocm-smi", "--showproductname")):
        try:
            completed = subprocess.run(
                command,
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=10,
            )
        except (FileNotFoundError, subprocess.SubprocessError):
            continue
        if completed.stdout.strip():
            return completed.stdout.strip()
    return None


def _run_nvidia_smi(*args: str) -> Optional[str]:
    try:
        completed = subprocess.run(
            ("nvidia-smi", *args),
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip()


def _parse_version(version: Optional[str]) -> Optional[Tuple[int, ...]]:
    if not version:
        return None
    match = re.search(r"(\d+(?:\.\d+)*)", version)
    if match is None:
        return None
    return tuple(int(part) for part in match.group(1).split("."))


def _driver_cuda_version() -> Optional[str]:
    output = _run_nvidia_smi()
    if not output:
        return None
    match = re.search(r"CUDA Version:\s*([0-9.]+)", output)
    return match.group(1) if match else None


def _visible_gpu_names() -> Tuple[str, ...]:
    output = _run_nvidia_smi("--query-gpu=name", "--format=csv,noheader")
    if not output:
        return ()
    return tuple(line.strip() for line in output.splitlines() if line.strip())


def get_cuda_unavailable_diagnostic() -> Optional[str]:
    """Explain the common case where nvidia-smi sees GPUs but PyTorch cannot.

    This intentionally avoids raising; callers can append the returned message
    to their own startup warnings or errors.
    """

    if torch.cuda.is_available():
        return None

    if is_rocm():
        return (
            f"PyTorch is a ROCm build (torch={torch.__version__}, torch.version.hip={torch.version.hip}) "
            "but no GPU is usable. Check that the amdgpu driver is loaded, that your user is in the "
            "`render` and `video` groups, and that the ROCm version matches the PyTorch wheel. "
            "On officially unsupported GPUs you may need HSA_OVERRIDE_GFX_VERSION."
        )

    if torch.version.cuda is None and _run_amd_smi():
        return (
            f"An AMD GPU is visible to amd-smi/rocm-smi, but PyTorch (torch={torch.__version__}) is a CPU-only "
            "build. Install a ROCm wheel with `python scripts/install_compatible_torch.py`, "
            "then rerun `pip install -e .`."
        )

    gpu_names = _visible_gpu_names()
    if not gpu_names:
        return None

    torch_cuda = torch.version.cuda
    driver_cuda = _driver_cuda_version()
    torch_cuda_version = _parse_version(torch_cuda)
    driver_cuda_version = _parse_version(driver_cuda)

    detail = (
        f"nvidia-smi sees {len(gpu_names)} GPU(s): {', '.join(gpu_names)}; "
        f"PyTorch reports torch={torch.__version__}, torch.version.cuda={torch_cuda}, "
        f"driver CUDA={driver_cuda}."
    )
    if torch_cuda_version and driver_cuda_version and torch_cuda_version > driver_cuda_version:
        detail += " The installed PyTorch CUDA runtime is newer than the NVIDIA driver supports."

    return (
        detail
        + " Reinstall a compatible PyTorch wheel with "
        + "`python scripts/install_compatible_torch.py`, then rerun `pip install -e .`."
    )
