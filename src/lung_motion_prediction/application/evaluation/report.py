"""Aggregate ``results.parquet`` of a run by subject, horizon step and fold."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl

METRICS = ("mae", "rmse", "vertex_displacement_error_mean", "hausdorff", "volume_relative_error")


def summarize_run(run_dir: Path) -> dict[str, Any]:
    table = pl.read_parquet(run_dir / "results.parquet")
    metrics = [m for m in METRICS if m in table.columns]
    aggs = [pl.col(m).mean().alias(m) for m in metrics]

    def group(keys: list[str]) -> list[dict[str, Any]]:
        return table.group_by(keys).agg(aggs).sort(keys).to_dicts()

    report = {
        "by_model": group(["model"]),
        "by_subject": group(["model", "subject_id"]),
        "by_horizon_step": group(["model", "horizon_step"]),
        "by_fold": group(["model", "sequence_id", "fold"]),
        "scope": "temporal generalisation within each sequence; not across subjects",
    }
    (run_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2, default=str))
    return report
