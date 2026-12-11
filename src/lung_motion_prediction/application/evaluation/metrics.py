"""Spatial and temporal metrics. Positions are ``(W, H, N, 3)`` (windows, horizon, vertices, xyz)."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import KDTree

from lung_motion_prediction.application.feature_extraction import geometry

FloatArray = NDArray[np.floating]


def hausdorff_distance(a: FloatArray, b: FloatArray) -> float:
    """Symmetric Hausdorff distance between two vertex sets ``(N, 3)``."""
    d_ab = KDTree(b).query(a)[0].max()
    d_ba = KDTree(a).query(b)[0].max()
    return float(max(d_ab, d_ba))


def spatial_metrics(
    pred: FloatArray,
    truth: FloatArray,
    surface_points: int,
    faces: NDArray[np.int64] | None,
    max_hausdorff_windows: int = 64,
) -> dict[str, Any]:
    """Per-horizon metrics in coordinate units. Volume is reported only for closed surfaces."""
    err = pred.astype(np.float64) - truth.astype(np.float64)  # (W, H, N, 3)
    vertex_err = np.linalg.norm(err, axis=-1)  # (W, H, N)
    h = pred.shape[1]
    out: dict[str, Any] = {
        "mae": [float(np.abs(err[:, k]).mean()) for k in range(h)],
        "mse": [float((err[:, k] ** 2).mean()) for k in range(h)],
        "rmse": [float(np.sqrt((err[:, k] ** 2).mean())) for k in range(h)],
        "vertex_displacement_error_mean": [float(vertex_err[:, k].mean()) for k in range(h)],
        "vertex_displacement_error_p95": [float(np.quantile(vertex_err[:, k], 0.95)) for k in range(h)],
        "euclidean_distance_error_max": [float(vertex_err[:, k].max()) for k in range(h)],
        "n_windows": int(pred.shape[0]),
    }
    out["temporal_rmse_per_step"] = out["rmse"]  # error as a function of the prediction step
    sel = np.linspace(0, pred.shape[0] - 1, min(max_hausdorff_windows, pred.shape[0])).astype(int)
    out["hausdorff"] = [
        float(
            np.mean(
                [hausdorff_distance(pred[i, k, :surface_points], truth[i, k, :surface_points]) for i in sel]
            )
        )
        for k in range(h)
    ]
    out["volume_relative_error"] = None
    if faces is not None and geometry.is_closed_manifold(faces):
        vp = geometry.mesh_volume(pred[:, :, :surface_points], faces)
        vt = geometry.mesh_volume(truth[:, :, :surface_points], faces)
        if vp is not None and vt is not None:
            out["volume_relative_error"] = [
                float(np.mean(np.abs(vp[:, k] - vt[:, k]) / np.abs(vt[:, k]))) for k in range(h)
            ]
    return out


def summarize_scalar(metrics: dict[str, Any]) -> dict[str, float]:
    """Flatten the per-horizon lists into scalars (mean over horizon) for tables."""
    flat: dict[str, float] = {}
    for key, value in metrics.items():
        if isinstance(value, list) and value and value[0] is not None:
            flat[key] = float(np.mean(value))
    return flat
