"""Memory and resource diagnostic utilities for benchmarking."""

import gc
import resource
from typing import Any

import psutil
import torch
from torch import nn

MB = 1024**2


def _tensor_nbytes(t: torch.Tensor) -> int:
    """Real bytes, including torchao quantized tensors."""
    if hasattr(t, "__tensor_flatten__"):
        names, _ = t.__tensor_flatten__()
        return sum(_tensor_nbytes(getattr(t, n)) for n in names)
    return t.numel() * t.element_size()


def weights_size_mb(model: nn.Module) -> float:
    """Size of parameters + buffers.

    named_parameters already deduplicates shared weights.
    """
    total = sum(_tensor_nbytes(p.data) for p in model.parameters())
    total += sum(_tensor_nbytes(b) for b in model.buffers())
    return total / MB


def snapshot() -> dict[str, float]:
    """Current process memory. Collects garbage and clears cache."""
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()
        mps_alloc = torch.mps.current_allocated_memory() / MB
        mps_driver = torch.mps.driver_allocated_memory() / MB
    else:
        mps_alloc = mps_driver = 0.0
    return {
        "mps_allocated_mb": mps_alloc,
        "mps_driver_mb": mps_driver,
        "rss_mb": psutil.Process().memory_info().rss / MB,
        # On macOS ru_maxrss is in bytes (on Linux it is in KB)
        "peak_rss_mb": (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / MB
        ),
    }


def report(
    model: nn.Module, before: dict[str, float], tag: str
) -> dict[str, Any]:
    """Compare current state against snapshot before loading."""
    now = snapshot()
    return {
        "stage": tag,
        "weights_mb": round(weights_size_mb(model), 1),
        "mps_delta_mb": round(
            now["mps_allocated_mb"] - before["mps_allocated_mb"], 1
        ),
        "peak_rss_mb": round(now["peak_rss_mb"], 1),
    }
