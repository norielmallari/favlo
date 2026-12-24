"""Open the checkpoint on CUDA."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def open_device(
    path: Path,
    *,
    kv_cache: str = "half",
    console: Any = None,
    resident_percent: float | None = None,
    max_memory: str | int | None = None,
    owner: str | None = None,
) -> Any:
    """Load the published checkpoint. BF16 planes are FP16. Experts stay packed."""
    from inkling_2_mini.cuda.forward import CudaRuntime

    return CudaRuntime(
        path,
        kv_cache=kv_cache,
        console=console,
        resident_percent=resident_percent,
        max_memory=max_memory,
        owner=owner,
    )
