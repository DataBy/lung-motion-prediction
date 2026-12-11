"""Viewer service: loads the official inference engine, precomputes what the UI streams and
produces step-by-step traces of one forecast for the math window."""

from __future__ import annotations

import base64
import gzip
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from lung_motion_prediction.application.inference.predictor import LungMotionPredictor
from lung_motion_prediction.infrastructure.serialization.onnx_runtime import OnnxSession
from lung_viewer.lstm_trace import NetworkTrace

log = logging.getLogger("lung_viewer")

F64 = NDArray[np.float64]


def enc(arr: NDArray[Any]) -> dict[str, Any]:
    """Compact JSON encoding of an array: little-endian float32, base64."""
    a = np.ascontiguousarray(np.asarray(arr, dtype="<f4"))
    return {"dtype": "f32", "shape": list(a.shape), "data": base64.b64encode(a.tobytes()).decode("ascii")}


def closed_mesh_volume(positions: NDArray[np.floating], faces: NDArray[np.integer]) -> F64:
    """Enclosed volume per frame (divergence theorem), ``positions`` (T, N, 3) -> (T,)."""
    tri = positions[:, faces, :].astype(np.float64)
    triple = np.einsum("tfi,tfi->tf", tri[:, :, 0], np.cross(tri[:, :, 1], tri[:, :, 2]))
    return np.abs(triple.sum(axis=1) / 6.0)


@dataclass
class Blob:
    raw_nbytes: int
    dtype: str
    shape: tuple[int, ...]
    gz: bytes


class ViewerService:
    def __init__(self, artifact_dir: Path, assets_dir: Path) -> None:
        t0 = time.perf_counter()
        self.artifact_dir, self.assets_dir = artifact_dir, assets_dir
        # The project's own stand-alone engine: verifies checksums and the contract on load.
        self.predictor = LungMotionPredictor.load(artifact_dir, device="cpu", verify_checksums=True)
        c = self.predictor.contract
        self.contract = c
        self.h, self.k, self.t_in = c.prediction_steps, c.n_components, c.input_steps
        self.dt = float(c.time_step_s or 0.4444444444444444)
        self.session = OnnxSession(artifact_dir / "model.onnx")  # batched replay of the same graph

        read = lambda name: json.loads((artifact_dir / name).read_text())  # noqa: E731
        self.manifest, self.config = read("manifest.json"), read("config.json")
        self.metrics, self.metadata = read("metrics.json"), read("metadata.json")
        self.assets_info = json.loads((assets_dir / "assets.json").read_text())

        self.mean = np.load(artifact_dir / "pca_mean.npy").astype(np.float64)
        self.components = np.load(artifact_dir / "pca_components.npy").astype(np.float64)
        prep = np.load(artifact_dir / "preprocessing.npz")
        self.coeff_mean = prep["coeff_mean"].astype(np.float64)
        self.coeff_scale = prep["coeff_scale"].astype(np.float64)
        faces = self.predictor.faces
        if faces is None:
            raise RuntimeError("the artifact has no mesh topology; the viewer needs surface triangles")
        self.left_faces = faces.astype(np.int32)
        self.n_surface = int(c.n_surface_points)

        self.left = np.load(assets_dir / "left_positions.npy").astype(np.float32)
        self.right = np.load(assets_dir / "right_positions.npy").astype(np.float32)
        self.right_faces = np.load(assets_dir / "right_faces.npy").astype(np.int32)
        self.n_frames = int(self.left.shape[0])
        self.net = NetworkTrace.load(assets_dir / "lstm_weights.npz", self.h, self.k)

        self._precompute()
        self._blobs: dict[str, Blob] = {}
        self._register_blobs()
        log.info("viewer service ready in %.1f s", time.perf_counter() - t0)

    # ------------------------------------------------------------------ precomputation
    def _precompute(self) -> None:
        t, n = self.left.shape[:2]
        flat = self.left.reshape(t, -1).astype(np.float64)
        self.coeffs = (flat - self.mean) @ self.components.T  # (T, K)
        self.z = (self.coeffs - self.coeff_mean) / self.coeff_scale

        # PCA diagnostics measured on the whole sequence (the artifact stores only the training total).
        centered = flat - flat.mean(axis=0)
        total_var = float((centered**2).sum() / (t - 1))
        comp_var = self.coeffs.var(axis=0, ddof=1)
        self.explained_ratio = comp_var / total_var
        recon = self.coeffs @ self.components + self.mean
        self.recon_rmse = np.sqrt(((recon - flat) ** 2).mean(axis=1))  # (T,) mm

        # Every window of the sequence through the exported ONNX graph, in one batch.
        windows = sliding_window_view(self.z, self.t_in, axis=0).transpose(0, 2, 1)  # (T-15, 16, K)
        dz = self.session(windows.astype(np.float32)).astype(np.float64)  # (T-15, H, K)
        self.pred_dc = np.full((t, self.h, self.k), np.nan)
        self.pred_dc[self.t_in - 1 :] = dz * self.coeff_scale

        # Errors against the observed future (RMSE over all coordinates, as in metrics.json).
        self.errors = np.full((t, self.h, 3), np.nan)  # [..., 0]=PCA-LSTM, 1=persistence, 2=const. velocity
        self.vde = np.full((t, self.h), np.nan)  # mean per-vertex Euclidean error of the model
        for step in range(1, self.h + 1):
            ks = np.arange(self.t_in - 1, t - step)
            true_d = flat[ks + step] - flat[ks]
            ai_d = self.pred_dc[ks, step - 1] @ self.components
            cv_d = step * (flat[ks] - flat[ks - 1])
            for j, d in enumerate((ai_d, np.zeros_like(true_d), cv_d)):
                self.errors[ks, step - 1, j] = np.sqrt(((d - true_d) ** 2).mean(axis=1))
            self.vde[ks, step - 1] = np.linalg.norm((ai_d - true_d).reshape(len(ks), n, 3), axis=2).mean(axis=1)

        # Physiological signals for the timeline.
        ref_surface = self.mean.reshape(n, 3)[: self.n_surface]
        dome = np.argsort(ref_surface[:, 2])[:40]  # most caudal surface vertices = diaphragm dome
        self.dome_si = self.left[:, dome, 2].astype(np.float64).mean(axis=1)
        self.vol_left = closed_mesh_volume(self.left[:, : self.n_surface], self.left_faces) / 1000.0
        n_r = int(self.assets_info["right"]["n_surface_points"])
        self.vol_right = closed_mesh_volume(self.right[:, :n_r], self.right_faces) / 1000.0

        # Sanity check: the batched replay must agree with the official engine.
        k_chk = self.t_in - 1 + (t - self.t_in) // 2
        official = self.predictor.predict(self.left[k_chk - self.t_in + 1 : k_chk + 1])
        replay = (self.pred_dc[k_chk] @ self.components).reshape(self.h, n, 3)
        self.replay_max_abs_mm = float(np.abs(official.displacements - replay).max())
        log.info("batched replay vs LungMotionPredictor.predict: max |diff| = %.2e mm", self.replay_max_abs_mm)

    def _register_blobs(self) -> None:
        def add(name: str, arr: NDArray[Any], dtype: str) -> None:
            a = np.ascontiguousarray(arr.astype("<f4" if dtype == "f32" else "<i4"))
            self._blobs[name] = Blob(a.nbytes, dtype, tuple(a.shape), gzip.compress(a.tobytes(), compresslevel=4))

        add("left_positions", self.left, "f32")
        add("right_positions", self.right, "f32")
        add("left_faces", self.left_faces, "i32")
        add("right_faces", self.right_faces, "i32")
        add("pca_mean", self.mean, "f32")
        add("pca_components", self.components, "f32")
        add("coeffs", self.coeffs, "f32")
        add("pred_dc", self.pred_dc, "f32")
        add("errors", self.errors, "f32")
        add("vde", self.vde, "f32")
        signals = np.stack([self.dome_si, self.coeffs[:, 0], self.vol_left, self.vol_right, self.recon_rmse], axis=1)
        add("signals", signals, "f32")

    def blob(self, name: str) -> Blob | None:
        return self._blobs.get(name)

    # ------------------------------------------------------------------ metadata
    def split_of(self, frame: int) -> str:
        for part in ("test", "train", "val"):
            if any(a <= frame < b for a, b in self.assets_info["split"][part]):
                return part
        return "purge"

    def meta(self) -> dict[str, Any]:
        c = self.contract
        return {
            "contract": self.manifest["contract"],
            "config": self.config,
            "metrics": self.metrics,
            "metadata": {
                k: self.metadata.get(k)
                for k in ("model_name", "model_version", "sequence_id", "subject_id", "fold", "seed",
                          "generalisation_scope", "timestamp_utc", "software")
            },
            "assets": self.assets_info,
            "n_frames": self.n_frames,
            "time_step_s": self.dt,
            "input_steps": c.input_steps,
            "prediction_steps": c.prediction_steps,
            "n_components": c.n_components,
            "n_vertices": c.n_vertices,
            "n_surface_points": c.n_surface_points,
            "coeff_mean": self.coeff_mean.tolist(),
            "coeff_scale": self.coeff_scale.tolist(),
            "explained_ratio": self.explained_ratio.tolist(),
            "n_parameters": self.net.n_parameters,
            "onnx_providers": self.predictor.providers,
            "replay_max_abs_mm": self.replay_max_abs_mm,
            "test_summary": self._test_summary(),
            "blobs": {k: {"dtype": b.dtype, "shape": list(b.shape), "bytes": b.raw_nbytes}
                      for k, b in self._blobs.items()},
            "signals": ["dome_si_mm", "pc1", "volume_left_ml", "volume_right_ml", "pca_recon_rmse_mm"],
        }

    def _test_summary(self) -> dict[str, Any]:
        """Replayed pooled RMSE per horizon on the fold's test block.

        Uses exactly the evaluation windows of the training run (input and all targets inside the
        block), so it must reproduce ``metrics.json``; the UI shows both side by side.
        """
        a, b = self.assets_info["split"]["test"][0]
        ks = np.arange(a + self.t_in - 1, b - self.h)  # last observed frame of each test window
        out: dict[str, Any] = {"n_windows": int(ks.size)}
        for j, name in enumerate(("pca_lstm", "persistence", "constant_velocity")):
            out[name] = [float(np.sqrt(np.mean(self.errors[ks, s, j] ** 2))) for s in range(self.h)]
        return out

    # ------------------------------------------------------------------ traces
    def _trace(self, frames: NDArray[np.floating]) -> dict[str, Any]:
        window = self.predictor.validate_frames(frames)  # contract checks of the official engine
        official = self.predictor.predict(window, horizon=self.h)
        coeffs = (window.reshape(window.shape[0], -1) - self.mean) @ self.components.T  # (16, K)
        z = (coeffs - self.coeff_mean) / self.coeff_scale
        t0 = time.perf_counter()
        tr = self.net.forward(z)
        numpy_ms = (time.perf_counter() - t0) * 1e3
        onnx_dz = self.session(z[None].astype(np.float32))[0].astype(np.float64)
        deltas_z = tr["deltas_z"]
        deltas_c = onnx_dz * self.coeff_scale
        mag = np.linalg.norm(official.displacements.astype(np.float64), axis=2)  # (H, N)
        layers = [{key: enc(val) for key, val in layer.items()} for layer in tr["layers"]]
        return {
            "coeffs": enc(coeffs),
            "z": enc(z),
            "layers": layers,
            "head_pre": enc(tr["head_pre"]),
            "head_act": enc(tr["head_act"]),
            "deltas_z": enc(onnx_dz),
            "deltas_z_numpy": enc(deltas_z),
            "deltas_c": enc(deltas_c),
            "parity_max_abs": float(np.abs(deltas_z - onnx_dz).max()),
            "displacement": {
                "mean_mm": mag.mean(axis=1).tolist(),
                "p95_mm": np.quantile(mag, 0.95, axis=1).tolist(),
                "max_mm": mag.max(axis=1).tolist(),
                "magnitude_last": enc(mag[-1]),
            },
            "timing": {"official_ms": official.latency_ms, "numpy_ms": numpy_ms},
        }

    def trace_frame(self, frame: int) -> dict[str, Any]:
        lo = frame - self.t_in + 1
        if lo < 0 or frame >= self.n_frames:
            raise ValueError(f"frame must be in [{self.t_in - 1}, {self.n_frames - 1}]")
        out = self._trace(self.left[lo : frame + 1])
        avail = [frame + s < self.n_frames for s in range(1, self.h + 1)]
        err = self.errors[frame]
        out.update(
            {
                "frame": frame,
                "time_s": frame * self.dt,
                "window": [lo, frame],
                "split": self.split_of(frame),
                "window_splits": sorted({self.split_of(f) for f in range(lo, min(frame + self.h, self.n_frames - 1) + 1)}),
                "truth": {
                    "available": avail,
                    "rmse": {name: [None if not ok else float(err[s, j]) for s, ok in enumerate(avail)]
                             for j, name in enumerate(("pca_lstm", "persistence", "constant_velocity"))},
                    "vde_mm": [None if not ok else float(self.vde[frame, s]) for s, ok in enumerate(avail)],
                },
            }
        )
        return out

    def trace_custom(self, frames: NDArray[np.floating]) -> dict[str, Any]:
        out = self._trace(frames)
        out.update({"frame": None, "split": "custom"})
        return out
