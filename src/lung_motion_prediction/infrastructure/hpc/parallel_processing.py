"""Independent data-parallel maps. Pick ONE backend per run; never nest them with DDP."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import TypeVar

from lung_motion_prediction.infrastructure.hpc.device_manager import allocated_cpu_count

T = TypeVar("T")
R = TypeVar("R")


def resolve_workers(requested: int) -> int:
    """``0`` means "all CPUs allocated to this job"; never exceeds the allocation."""
    available = allocated_cpu_count()
    return available if requested <= 0 else min(requested, available)


def parallel_map[T, R](
    func: Callable[[T], R],
    items: Sequence[T],
    backend: str = "sequential",
    n_workers: int = 1,
) -> list[R]:
    """Order-preserving map. ``func`` must be picklable for ``processes``/``dask``."""
    workers = min(resolve_workers(n_workers), max(len(items), 1))
    if backend == "sequential" or workers <= 1 or len(items) <= 1:
        return [func(item) for item in items]
    if backend == "processes":
        with ProcessPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(func, items))
    if backend == "dask":
        import dask  # type: ignore[import-not-found,unused-ignore]  # optional dependency (extra: hpc)

        os.environ.setdefault("OMP_NUM_THREADS", "1")
        delayed = [dask.delayed(func)(item) for item in items]
        return list(dask.compute(*delayed, scheduler="processes", num_workers=workers))
    raise ValueError(f"unknown parallel backend: {backend}")
