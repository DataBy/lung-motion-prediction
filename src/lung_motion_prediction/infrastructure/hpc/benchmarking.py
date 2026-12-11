"""Reproducible timing utilities: warm-up, repetitions, CUDA synchronisation, CSV/Parquet/JSON export.

Results are measurements only; nothing here estimates or extrapolates.
"""

from __future__ import annotations

import json
import resource
import statistics
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import polars as pl

Category = Literal["end_to_end", "kernel"]


@dataclass(slots=True)
class BenchmarkResult:
    name: str
    category: Category
    status: str  # "measured" | "skipped"
    repeats: int = 0
    warmup: int = 0
    mean_s: float | None = None
    std_s: float | None = None
    median_s: float | None = None
    min_s: float | None = None
    max_s: float | None = None
    n_items: int | None = None
    throughput_items_per_s: float | None = None
    peak_rss_delta_bytes: int | None = None
    peak_vram_bytes: int | None = None
    n_workers: int | None = None
    note: str = ""
    extra: dict[str, Any] = field(default_factory=dict)


def skipped(name: str, category: Category, reason: str) -> BenchmarkResult:
    return BenchmarkResult(name, category, "skipped", note=reason)


def _cuda_sync() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.synchronize()


def time_callable(
    name: str,
    fn: Callable[[], Any],
    *,
    category: Category = "end_to_end",
    repeats: int = 5,
    warmup: int = 1,
    n_items: int | None = None,
    cuda: bool = False,
    n_workers: int | None = None,
    note: str = "",
) -> BenchmarkResult:
    """Time ``fn``. With ``cuda=True`` the device is synchronised before and after each call, so the
    measurement covers the kernels, not just their launch."""
    sync = _cuda_sync if cuda else (lambda: None)
    vram: int | None = None
    if cuda:
        import torch

        torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        fn()
    sync()
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    samples: list[float] = []
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        samples.append(time.perf_counter() - t0)
    rss_after = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if cuda:
        import torch

        vram = int(torch.cuda.max_memory_allocated())
    mean = statistics.fmean(samples)
    return BenchmarkResult(
        name,
        category,
        "measured",
        repeats,
        warmup,
        mean,
        statistics.stdev(samples) if len(samples) > 1 else 0.0,
        statistics.median(samples),
        min(samples),
        max(samples),
        n_items,
        (n_items / mean) if n_items else None,
        # ru_maxrss is the process-lifetime peak (KiB on Linux): the delta is only >0 if this stage
        # raised the peak, so read it together with ``peak_rss_total_bytes``.
        max(rss_after - rss_before, 0) * 1024,
        vram,
        n_workers,
        note,
        {"peak_rss_total_bytes": rss_after * 1024},
    )


def add_scaling_columns(results: list[BenchmarkResult], baseline_workers: int = 1) -> None:
    """Speedup = T(baseline) / T(p); parallel efficiency = speedup * baseline / p."""
    base = next((r for r in results if r.n_workers == baseline_workers and r.mean_s), None)
    if base is None or base.mean_s is None:
        return
    for r in results:
        if r.mean_s and r.n_workers:
            speedup = base.mean_s / r.mean_s
            r.extra["speedup"] = speedup
            r.extra["parallel_efficiency"] = speedup * baseline_workers / r.n_workers


def write_results(
    results: list[BenchmarkResult], out_dir: Path, environment: dict[str, Any]
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            **{k: v for k, v in asdict(r).items() if k != "extra"},
            **{f"extra_{k}": v for k, v in r.extra.items()},
        }
        for r in results
    ]
    df = pl.DataFrame(rows, infer_schema_length=None)
    paths = {
        "csv": out_dir / "results.csv",
        "parquet": out_dir / "results.parquet",
        "json": out_dir / "results.json",
    }
    df.write_csv(paths["csv"])
    df.write_parquet(paths["parquet"])
    paths["json"].write_text(
        json.dumps(
            {"environment": environment, "results": [asdict(r) for r in results]}, indent=2, default=str
        )
    )
    return paths
