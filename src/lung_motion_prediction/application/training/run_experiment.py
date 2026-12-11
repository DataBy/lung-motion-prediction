"""Use case: for every sequence and temporal fold, fit PCA, train a recurrent model, and evaluate
it against the persistence and constant-velocity baselines.

Each sequence is an independent experiment because the dataset provides no vertex correspondence
across sequences. Results therefore measure *temporal* generalisation within one sequence and say
nothing about generalisation to new subjects.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from lung_motion_prediction.application.evaluation.metrics import spatial_metrics
from lung_motion_prediction.application.preprocessing.normalization import Standardizer
from lung_motion_prediction.application.preprocessing.splitting import (
    TemporalFold,
    assert_no_leakage,
    blocked_folds,
    loso_folds,
)
from lung_motion_prediction.application.preprocessing.windows import make_windows
from lung_motion_prediction.application.training.protocols import TrainingBackend
from lung_motion_prediction.application.training.provenance import provenance, utc_now
from lung_motion_prediction.config import ProjectConfig, WindowConfig
from lung_motion_prediction.domain.ports import DatasetRepository

logger = logging.getLogger(__name__)
LATENCY_REPEATS = 5


def _gather_segments(segments: tuple[tuple[int, int], ...]) -> np.ndarray:
    return np.concatenate([np.arange(a, b) for a, b in segments]) if segments else np.empty(0, np.int64)


def _baseline_positions(
    positions: np.ndarray, first: np.ndarray, input_steps: int, horizon: int
) -> dict[str, np.ndarray]:
    last = positions[first + input_steps - 1].astype(np.float64)  # (W, N, 3)
    velocity = last - positions[first + input_steps - 2].astype(np.float64)
    steps = np.arange(1, horizon + 1, dtype=np.float64)[None, :, None, None]
    return {
        "persistence": np.broadcast_to(last[:, None], (last.shape[0], horizon, *last.shape[1:])).copy(),
        "constant_velocity": last[:, None] + steps * velocity[:, None],
    }


def _delta_windows(
    zn: np.ndarray, segments: tuple[tuple[int, int], ...], win: WindowConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Standardised input windows and targets expressed as deltas from the last input step."""
    x, y, _ = make_windows(zn, list(segments), win.input_steps, win.prediction_steps, win.stride)
    return x.astype(np.float32), (y - x[:, -1:, :]).astype(np.float32)


def evaluate_fold(
    positions: np.ndarray,
    faces: np.ndarray | None,
    n_surface: int,
    basis: Any,
    standardizer: Standardizer,
    trained: Any,
    fold: TemporalFold,
    input_steps: int,
    horizon: int,
    stride: int,
    zn: np.ndarray,
) -> dict[str, Any]:
    """Evaluate the trained model and the baselines on the held-out block."""
    x, _, first = make_windows(zn, list(fold.test), input_steps, horizon, stride)
    if x.shape[0] == 0:
        raise ValueError("test block too short for one window")
    n_vertices = positions.shape[1]
    idx = first[:, None] + input_steps + np.arange(horizon)[None, :]
    truth = positions[idx].astype(np.float64)  # (W, H, N, 3)

    preds = _baseline_positions(positions, first, input_steps, horizon)
    delta_n = trained.predict(x)  # standardised coefficient deltas
    disp = basis.reconstruct_displacement(delta_n * standardizer.scale, n_vertices)
    preds["pca_" + trained.architecture] = (
        positions[first + input_steps - 1][:, None].astype(np.float64) + disp
    )

    # Latency/throughput of the learned model's forward pass (warm-up excluded).
    trained.predict(x[:1])
    t0 = time.perf_counter()
    for _ in range(LATENCY_REPEATS):
        trained.predict(x)
    elapsed = (time.perf_counter() - t0) / LATENCY_REPEATS

    test_frames = positions[_gather_segments(fold.test)]
    recon = basis.reconstruct(basis.project(test_frames), n_vertices)
    recon_err = np.linalg.norm(recon - test_frames.astype(np.float64), axis=-1)
    return {
        "models": {name: spatial_metrics(p, truth, n_surface, faces) for name, p in preds.items()},
        "pca_reconstruction_rmse": float(np.sqrt((recon_err**2).mean())),
        "pca_reconstruction_max": float(recon_err.max()),
        "inference_latency_ms_per_window": elapsed / x.shape[0] * 1e3,
        "inference_windows_per_second": x.shape[0] / elapsed,
        "n_test_windows": int(x.shape[0]),
    }


def run_experiment(
    cfg: ProjectConfig,
    repository: DatasetRepository,
    backend: TrainingBackend,
    project_root: Path,
    sequence_ids: list[str] | None = None,
    folds: list[int] | None = None,
    output_dir: Path | None = None,
    resume: bool = False,
    max_epochs: int | None = None,
    dataset_fingerprint: str | None = None,
) -> dict[str, Any]:
    ids = sequence_ids or repository.sequence_ids()
    if not ids:
        raise FileNotFoundError("no processed sequences; run `lmp preprocess` first")
    win = cfg.windows
    window_length = win.input_steps + win.prediction_steps
    out_root = output_dir or cfg.paths.experiment_dir / time.strftime("run_%Y%m%d_%H%M%S")
    main = backend.is_main_process()
    if main:
        out_root.mkdir(parents=True, exist_ok=True)
    started = utc_now()

    if cfg.split.strategy == "loso":
        subjects = [repository.sequence_info(i)["subject_id"] for i in ids]
        loso_folds(subjects, cfg.split.cross_subject_correspondence_verified)  # raises if unverified
        raise NotImplementedError(
            "Cross-subject training needs registered meshes with a shared vertex layout; "
            "the dataset provides none, so no cross-subject trainer exists."
        )

    rows: list[dict[str, Any]] = []
    fold_summaries: list[dict[str, Any]] = []
    for seq_id in ids:
        info = repository.sequence_info(seq_id)
        t_len = info["shape"][0]
        positions = repository.read_frames(seq_id, 0, t_len)
        faces = repository.read_faces(seq_id)
        n_surface = info["n_surface_points"]
        units = info["spatial_units"] if info["attrs"].get("spatial_units_status") != "unverified" else None
        all_folds = blocked_folds(t_len, cfg.split.n_folds, window_length, cfg.split.val_fraction_of_train)
        for fold in all_folds:
            if folds is not None and fold.index not in folds:
                continue
            assert_no_leakage(fold, window_length)
            fold_dir = out_root / seq_id / f"fold_{fold.index}"
            t_fold = time.perf_counter()
            train_idx = _gather_segments(fold.train)
            basis = backend.fit_pca(positions[train_idx], cfg.pca.n_components)  # train frames only
            z = basis.project(positions)
            standardizer = Standardizer.fit(z[train_idx])  # train frames only
            zn = standardizer.transform(z)

            train_xy = _delta_windows(zn, fold.train, win)
            val_xy = _delta_windows(zn, fold.val, win)
            trained = backend.train(
                train=train_xy,
                val=val_xy,
                scale=standardizer.scale,
                n_components=basis.n_components,
                prediction_steps=win.prediction_steps,
                checkpoint_dir=fold_dir if main else None,
                resume=resume,
                max_epochs=max_epochs,
            )
            if main:
                evaluation = evaluate_fold(
                    positions,
                    faces,
                    n_surface,
                    basis,
                    standardizer,
                    trained,
                    fold,
                    win.input_steps,
                    win.prediction_steps,
                    win.stride,
                    zn,
                )
                evaluation.update(
                    spatial_units=units,
                    time_step_s=info["time_step_s"],
                    train=trained.summary(),
                    fold_seconds=time.perf_counter() - t_fold,
                    explained_variance_ratio_cumulative=float(basis.explained_variance_ratio.sum()),
                )
                fold_dir.mkdir(parents=True, exist_ok=True)
                np.savez(
                    fold_dir / "pca.npz",
                    mean=basis.mean,
                    components=basis.components,
                    explained_variance=basis.explained_variance,
                    total_variance=basis.total_variance,
                )
                np.savez(fold_dir / "preprocessing.npz", mean=standardizer.mean, scale=standardizer.scale)
                (fold_dir / "split.json").write_text(
                    json.dumps({"train": fold.train, "val": fold.val, "test": fold.test})
                )
                (fold_dir / "history.json").write_text(json.dumps(trained.history))
                (fold_dir / "metrics.json").write_text(json.dumps(evaluation, indent=2))
                for model, metrics in evaluation["models"].items():
                    for k in range(win.prediction_steps):
                        rows.append(
                            {
                                "sequence_id": seq_id,
                                "subject_id": info["subject_id"],
                                "fold": fold.index,
                                "model": model,
                                "horizon_step": k + 1,
                                **{
                                    m: v[k]
                                    for m, v in metrics.items()
                                    if isinstance(v, list) and v and v[0] is not None
                                },
                            }
                        )
                fold_summaries.append({"sequence_id": seq_id, "fold": fold.index, **evaluation["train"]})
                logger.info("%s fold %d done in %.1fs", seq_id, fold.index, evaluation["fold_seconds"])
            backend.barrier()

    summary: dict[str, Any] = {}
    if main and rows:
        table = pl.DataFrame(rows)
        table.write_parquet(out_root / "results.parquet")
        table.write_csv(out_root / "results.csv")
        by_model = (
            table.group_by("model")
            .agg(
                pl.col("rmse").mean(),
                pl.col("vertex_displacement_error_mean").mean(),
                pl.col("hausdorff").mean(),
            )
            .sort("model")
        )
        summary = {"output_dir": str(out_root), "by_model": by_model.to_dicts(), "n_rows": table.height}
        manifest = {
            "config": cfg.model_dump(mode="json"),
            "dataset_fingerprint": dataset_fingerprint,
            "started_utc": started,
            "finished_utc": utc_now(),
            "sequences": ids,
            "fold_summaries": fold_summaries,
            "generalisation_scope": "temporal, within-sequence only",
            **provenance(project_root, {"environment": backend.environment(), "seed": cfg.training.seed}),
        }
        (out_root / "experiment.json").write_text(json.dumps(manifest, indent=2, default=str))
    return {"summary": summary, "output_dir": out_root}
