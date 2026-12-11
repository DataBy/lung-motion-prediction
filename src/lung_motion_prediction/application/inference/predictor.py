"""Stand-alone inference engine for an exported artifact.

It needs only NumPy and ONNX Runtime (plus PyVista if VTK/VTP export is requested). It never
touches the training dataset, PyTorch or scikit-learn.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from lung_motion_prediction.domain.entities import PcaBasis, Prediction
from lung_motion_prediction.domain.model_contract import CONTRACT_VERSION, ModelContract


class ArtifactError(RuntimeError):
    """The artifact is missing files, fails its checksums or has an unsupported contract."""


class InvalidInputError(ValueError):
    """The supplied frames violate the model's input contract."""


class LungMotionPredictor:
    """Predict future vertex positions from observed frames (research/simulation use only)."""

    def __init__(
        self,
        contract: ModelContract,
        basis: PcaBasis,
        coeff_mean: NDArray[np.float64],
        coeff_scale: NDArray[np.float64],
        reference_geometry: NDArray[np.float64],
        faces: NDArray[np.int64] | None,
        session: Callable[[NDArray[np.float32]], NDArray[np.float32]],
        providers: list[str],
    ) -> None:
        self.contract = contract
        self._basis, self._mean, self._scale = basis, coeff_mean, coeff_scale
        self._reference, self._faces = reference_geometry, faces
        self._session, self.providers = session, providers
        self._extent = float(np.linalg.norm(np.ptp(reference_geometry, axis=0)))

    @classmethod
    def load(
        cls, artifact_path: str | Path, device: str = "cpu", verify_checksums: bool = True
    ) -> LungMotionPredictor:
        from lung_motion_prediction.infrastructure.serialization.onnx_runtime import OnnxSession

        root = Path(artifact_path)
        manifest_path = root / "manifest.json"
        if not manifest_path.exists():
            raise ArtifactError(f"{manifest_path} not found")
        manifest = json.loads(manifest_path.read_text())
        contract = ModelContract.model_validate(manifest["contract"])
        if contract.contract_version.split(".")[0] != CONTRACT_VERSION.split(".")[0]:
            raise ArtifactError(f"unsupported contract version {contract.contract_version}")
        if verify_checksums:
            for name, meta in manifest["files"].items():
                path = root / name
                if not path.exists():
                    raise ArtifactError(f"missing artifact file: {name}")
                if hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
                    raise ArtifactError(f"checksum mismatch: {name}")
        prep = np.load(root / "preprocessing.npz")
        components = np.load(root / "pca_components.npy")
        basis = PcaBasis(np.load(root / "pca_mean.npy"), components, np.zeros(components.shape[0]), 1.0)
        faces = None
        if (root / "mesh_topology.npz").exists():
            faces = np.load(root / "mesh_topology.npz")["faces"]
        session = OnnxSession(root / "model.onnx", device)
        return cls(
            contract,
            basis,
            prep["coeff_mean"],
            prep["coeff_scale"],
            np.load(root / "reference_geometry.npy"),
            faces,
            session,
            session.providers,
        )

    @property
    def faces(self) -> NDArray[np.int64] | None:
        return self._faces

    def validate_frames(self, frames: NDArray[np.floating]) -> NDArray[np.float64]:
        c = self.contract
        arr = np.asarray(frames)
        if arr.ndim != 3 or arr.shape[2] != 3:
            raise InvalidInputError(f"frames must have shape (T, N, 3), got {arr.shape}")
        if arr.shape[1] != c.n_vertices:
            raise InvalidInputError(
                f"expected {c.n_vertices} vertices (the trained topology), got {arr.shape[1]}"
            )
        if arr.shape[0] < c.input_steps:
            raise InvalidInputError(f"need at least {c.input_steps} frames, got {arr.shape[0]}")
        if not np.issubdtype(arr.dtype, np.floating):
            raise InvalidInputError(f"frames must be floating point, got {arr.dtype}")
        if not np.isfinite(arr).all():
            raise InvalidInputError("frames contain NaN or Inf")
        offset = float(np.linalg.norm(arr[-1].astype(np.float64).mean(0) - self._reference.mean(0)))
        if offset > self._extent:
            raise InvalidInputError(
                "frames are far from the reference geometry (centroid offset exceeds the mesh extent); "
                "wrong subject, vertex order or coordinate system?"
            )
        return arr[-c.input_steps :].astype(np.float64)

    def predict(self, frames: NDArray[np.floating], horizon: int | None = None) -> Prediction:
        c = self.contract
        horizon = c.prediction_steps if horizon is None else horizon
        if not 1 <= horizon <= c.prediction_steps:
            raise InvalidInputError(f"horizon must be in [1, {c.prediction_steps}] frames, got {horizon}")
        window = self.validate_frames(frames)
        t0 = time.perf_counter()
        z = (self._basis.project(window) - self._mean) / self._scale  # (T_in, K)
        deltas_n = self._session(z[None].astype(np.float32))[0].astype(np.float64)  # (H, K)
        disp = self._basis.reconstruct_displacement(deltas_n * self._scale, c.n_vertices)[:horizon]
        future = window[-1][None] + disp
        latency = (time.perf_counter() - t0) * 1e3
        return Prediction(disp.astype(np.float32), future.astype(np.float32), horizon, latency, c.time_step_s)

    def export_mesh(self, prediction: Prediction, step: int, path: str | Path) -> Path:
        """Write one predicted frame as ``.vtk``/``.vtp`` (needs the ``inference-vtk`` extra)."""
        from lung_motion_prediction.infrastructure.datasets.vtk_reader import write_vtk_mesh

        if self._faces is None:
            raise InvalidInputError("this artifact has no mesh topology; cannot write a mesh")
        if not 1 <= step <= prediction.horizon_steps:
            raise InvalidInputError(f"step must be in [1, {prediction.horizon_steps}]")
        out = Path(path)
        write_vtk_mesh(
            out, prediction.future_positions[step - 1][: self.contract.n_surface_points], self._faces
        )
        return out
