"""Write a trained fold as a self-contained model artifact (see docs/model_contract.md).

The export is atomic: files are written to ``<dir>.partial`` and renamed only after the ONNX model
reproduces the PyTorch outputs within tolerance. A failed parity check leaves no artifact behind.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from lung_motion_prediction.application.preprocessing.normalization import Standardizer
from lung_motion_prediction.application.preprocessing.windows import make_windows
from lung_motion_prediction.application.training.provenance import provenance
from lung_motion_prediction.config import ProjectConfig
from lung_motion_prediction.domain.entities import PcaBasis
from lung_motion_prediction.domain.model_contract import ModelContract, TensorSpec
from lung_motion_prediction.infrastructure.datasets.zarr_repository import ZarrDatasetRepository
from lung_motion_prediction.infrastructure.machine_learning.trainer import build_model
from lung_motion_prediction.infrastructure.serialization.checkpoint import load_checkpoint
from lung_motion_prediction.infrastructure.serialization.onnx_exporter import (
    INPUT_NAME,
    OUTPUT_NAME,
    OnnxParityError,
    export_onnx,
    verify_onnx_parity,
)

MODEL_NAME = "lung-motion-prediction"
LIMITATIONS = [
    "Research and simulation only; no clinical validation; not for autonomous surgery.",
    "Trained on ONE sequence of ONE volunteer: valid only for that vertex layout and subject.",
    "Evaluated with blocked temporal folds inside the sequence; no evidence of generalisation "
    "to new subjects.",
    "Predicts free-breathing surface motion, not intra-operative tissue deformation.",
    "Surface and interior grid points only; no internal anatomy.",
    "No uncertainty estimate is produced; do not extrapolate beyond the trained horizon.",
]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _fold_windows(
    cfg: ProjectConfig,
    fold_dir: Path,
    positions: np.ndarray,
    basis: PcaBasis,
    std: Standardizer,
    max_windows: int = 256,
) -> np.ndarray:
    split = json.loads((fold_dir / "split.json").read_text())
    zn = std.transform(basis.project(positions))
    segs = [tuple(s) for s in split["test"]]
    x, _, _ = make_windows(
        zn, segs, cfg.windows.input_steps, cfg.windows.prediction_steps, cfg.windows.stride
    )
    return x[:max_windows].astype(np.float32)


def export_from_run(
    cfg: ProjectConfig,
    run_dir: Path,
    sequence_id: str,
    fold: int,
    version: str,
    project_root: Path,
    output_root: Path | None = None,
    opset: int = 17,
) -> Path:
    fold_dir = run_dir / sequence_id / f"fold_{fold}"
    repo = ZarrDatasetRepository(cfg.paths.processed_dir / "sequences.zarr")
    info = repo.sequence_info(sequence_id)
    n_frames = info["shape"][0]
    positions = repo.read_frames(sequence_id, 0, n_frames)
    faces = repo.read_faces(sequence_id)
    n_vertices = positions.shape[1]

    pca = np.load(fold_dir / "pca.npz")
    basis = PcaBasis(pca["mean"], pca["components"], pca["explained_variance"], float(pca["total_variance"]))
    prep = np.load(fold_dir / "preprocessing.npz")
    std = Standardizer(prep["mean"], prep["scale"])
    metrics = json.loads((fold_dir / "metrics.json").read_text())
    experiment = json.loads((run_dir / "experiment.json").read_text())
    exp_cfg = ProjectConfig.model_validate(experiment["config"])  # the config the model was trained with

    win = exp_cfg.windows
    model = build_model(exp_cfg.model, basis.n_components, win.prediction_steps)
    model.load_state_dict(load_checkpoint(fold_dir / "best.pt")["model"])
    model.eval()

    root = output_root or cfg.paths.artifact_dir / "exports"
    final = root / MODEL_NAME / f"v{version}+{sequence_id}.f{fold}"
    partial = final.with_name(final.name + ".partial")
    if partial.exists():
        shutil.rmtree(partial)
    partial.mkdir(parents=True)

    try:
        export_onnx(model, win.input_steps, basis.n_components, partial / "model.onnx", opset)
        rng = np.random.default_rng(exp_cfg.training.seed)
        real = _fold_windows(exp_cfg, fold_dir, positions, basis, std)
        samples = np.concatenate(
            [rng.standard_normal((64, win.input_steps, basis.n_components)).astype(np.float32), real]
        )
        parity = verify_onnx_parity(model, partial / "model.onnx", samples)
        if not parity.passed:
            raise OnnxParityError(
                f"ONNX/PyTorch mismatch: max abs {parity.max_abs_diff:.3e} "
                f"(atol={parity.atol}, rtol={parity.rtol}); export aborted"
            )

        torch.save(
            {
                "state_dict": model.state_dict(),
                "model_config": exp_cfg.model.model_dump(),
                "n_components": basis.n_components,
                "prediction_steps": win.prediction_steps,
                "input_steps": win.input_steps,
            },
            partial / "model.pt",
        )
        np.savez(partial / "preprocessing.npz", coeff_mean=std.mean, coeff_scale=std.scale)
        np.save(partial / "pca_components.npy", basis.components)
        np.save(partial / "pca_mean.npy", basis.mean)
        np.save(partial / "reference_geometry.npy", basis.mean.reshape(n_vertices, 3))
        if faces is not None:
            np.savez(partial / "mesh_topology.npz", faces=faces, n_surface_points=info["n_surface_points"])

        units_verified = info["attrs"].get("spatial_units_status") in (
            "verified_by_documented_volumes",
            "declared_by_config",
        )
        contract = ModelContract(
            model_version=version,
            architecture=exp_cfg.model.architecture,
            inputs=[
                TensorSpec(
                    name="frames",
                    shape=["T>=input_steps", n_vertices, 3],
                    dtype="float32",
                    description="Public input: observed positions, oldest first; the last "
                    f"{win.input_steps} frames are used.",
                ),
                TensorSpec(
                    name=INPUT_NAME,
                    shape=["batch", win.input_steps, basis.n_components],
                    dtype="float32",
                    description="ONNX graph input: standardised PCA coefficients.",
                ),
            ],
            outputs=[
                TensorSpec(
                    name="future_positions",
                    shape=["horizon", n_vertices, 3],
                    dtype="float32",
                    description="Public output: last observed frame plus predicted displacement.",
                ),
                TensorSpec(
                    name=OUTPUT_NAME,
                    shape=["batch", win.prediction_steps, basis.n_components],
                    dtype="float32",
                    description="ONNX graph output: standardised coefficient "
                    "deltas relative to the last input step.",
                ),
            ],
            input_steps=win.input_steps,
            prediction_steps=win.prediction_steps,
            n_vertices=n_vertices,
            n_components=basis.n_components,
            n_surface_points=info["n_surface_points"],
            has_faces=faces is not None,
            coordinate_system=info["coordinate_system"],
            spatial_units=info["spatial_units"] if units_verified else None,
            spatial_units_verified=units_verified,
            time_step_s=info["time_step_s"],
            time_step_source=info["attrs"].get("time_step_source"),
            preprocessing=[
                "frames -> PCA coefficients: (flatten(frames) - pca_mean) @ pca_components.T",
                "standardise: (coefficients - coeff_mean) / coeff_scale",
            ],
            postprocessing=[
                "coefficient_deltas * coeff_scale -> physical coefficient deltas",
                "displacement = deltas @ pca_components, reshaped to (H, N, 3)",
                "future_positions = last observed frame + displacement",
            ],
            supported_topology=f"exactly {n_vertices} vertices in the order of reference_geometry.npy",
            reference_geometry_requirements=(
                "Input frames must use the same vertex ordering as reference_geometry.npy "
                "(the PCA mean shape). Meshes from other subjects or other registrations are unsupported."
            ),
            limitations=LIMITATIONS,
            onnx_validation={
                "max_abs_diff": parity.max_abs_diff,
                "max_rel_diff": parity.max_rel_diff,
                "atol": parity.atol,
                "rtol": parity.rtol,
                "n_samples": parity.n_samples,
                "passed": parity.passed,
                "runtime": "onnxruntime CPUExecutionProvider",
            },
        )
        (partial / "config.json").write_text(
            json.dumps(
                {
                    "model": exp_cfg.model.model_dump(),
                    "windows": exp_cfg.windows.model_dump(),
                    "pca": exp_cfg.pca.model_dump(),
                    "training": exp_cfg.training.model_dump(),
                },
                indent=2,
            )
        )
        (partial / "metadata.json").write_text(
            json.dumps(
                {
                    "model_name": MODEL_NAME,
                    "model_version": version,
                    "sequence_id": sequence_id,
                    "subject_id": info["subject_id"],
                    "fold": fold,
                    "research_only": True,
                    "clinical_validation": False,
                    "autonomous_surgery_supported": False,
                    "dataset_fingerprint": experiment.get("dataset_fingerprint"),
                    "training_environment": experiment.get("environment"),
                    "software": experiment.get("software"),
                    "seed": experiment.get("seed"),
                    "generalisation_scope": experiment.get("generalisation_scope"),
                    **provenance(project_root),
                },
                indent=2,
                default=str,
            )
        )
        (partial / "metrics.json").write_text(json.dumps(metrics, indent=2))
        (partial / "README.md").write_text(_readme(contract, sequence_id, fold))
        files = {
            p.name: {"sha256": _sha256(p), "bytes": p.stat().st_size}
            for p in sorted(partial.iterdir())
            if p.name != "manifest.json"
        }
        (partial / "manifest.json").write_text(
            json.dumps({"contract": contract.model_dump(mode="json"), "files": files}, indent=2)
        )
    except BaseException:
        shutil.rmtree(partial, ignore_errors=True)
        raise

    if final.exists():
        shutil.rmtree(final)
    partial.rename(final)
    return final


def _readme(contract: ModelContract, sequence_id: str, fold: int) -> str:
    c: Any = contract
    return (
        f"""# {c.model_name} v{c.model_version} ({sequence_id}, fold {fold})

**Research and simulation only.** `research_only=true`, `clinical_validation=false`,
`autonomous_surgery_supported=false`. Do not use for clinical decisions or to drive instruments.

- Architecture: PCA ({c.n_components} components) + {c.architecture.upper()}
- Input: last {c.input_steps} frames, shape `(T, {c.n_vertices}, 3)`; output up to {c.prediction_steps} future frames.
- Spatial units: {c.spatial_units or "not verified"}; time step: {c.time_step_s or "unknown"} s
- Load: `LungMotionPredictor.load(path)`; verify files against `manifest.json` checksums.

## Limitations
"""
        + "\n".join(f"- {line}" for line in c.limitations)
        + "\n"
    )
