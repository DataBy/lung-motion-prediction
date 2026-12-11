"""Synthetic end-to-end: VTK files -> Zarr -> train/evaluate -> ONNX artifact -> inference."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from tests.conftest import ROOT
from tests.fixtures.synthetic import write_vtk_dataset

from lung_motion_prediction.application.inference.predictor import (
    ArtifactError,
    InvalidInputError,
    LungMotionPredictor,
)
from lung_motion_prediction.application.ingestion.build_dataset import build_dataset
from lung_motion_prediction.application.training.run_experiment import run_experiment
from lung_motion_prediction.config import ProjectConfig
from lung_motion_prediction.infrastructure.datasets.dataset_scanner import VtkDatasetSource
from lung_motion_prediction.infrastructure.serialization.artifact_exporter import export_from_run
from lung_motion_prediction.infrastructure.serialization.onnx_exporter import (
    OnnxParityError,
    verify_onnx_parity,
)
from lung_motion_prediction.presentation.composition import build_repository, build_training_backend


@pytest.fixture
def built(fast_config: ProjectConfig, tmp_path: Path):  # type: ignore[no-untyped-def]
    raw = write_vtk_dataset(tmp_path / "raw", n_frames=120)
    cfg = fast_config.model_copy(update={"paths": fast_config.paths.model_copy(update={"raw_dir": raw})})
    repo = build_repository(cfg)
    summary = build_dataset(VtkDatasetSource(raw, cfg.dataset), repo, cfg, cfg.paths.metadata_dir)
    return cfg, repo, summary


@pytest.fixture
def trained(built):  # type: ignore[no-untyped-def]
    cfg, repo, summary = built
    result = run_experiment(
        cfg,
        repo,
        build_training_backend(cfg),
        ROOT,
        sequence_ids=["MRI1_EE_left"],
        folds=[1],
        dataset_fingerprint=summary["fingerprint"],
    )
    return cfg, repo, result["output_dir"]


def test_ingestion_builds_store_manifest_and_summary(built) -> None:  # type: ignore[no-untyped-def]
    cfg, repo, summary = built
    assert summary["n_sequences_stored"] == 2 and summary["n_files"] == 240 == summary["n_files_ok"]
    assert summary["documented_frame_rate_hz"] == 2.25
    assert repo.sequence_info("MRI1_EE_left")["shape"] == (120, 42 + 5, 3)
    assert (cfg.paths.metadata_dir / "manifest.parquet").exists()
    cross = summary["cross_sequence_correspondence"]
    assert cross["identical_vertex_count_across_sequences"] is False
    assert cross["cross_subject_training_allowed"] is False


def test_failed_validation_prevents_storage(fast_config: ProjectConfig, tmp_path: Path) -> None:
    raw = write_vtk_dataset(tmp_path / "raw", n_frames=10, subjects=("MRI1",))
    (raw / "EndExhalation/MRI1/MovingMRmesh/Left/state_0004.vtk").write_text("garbage")
    repo = build_repository(fast_config)
    summary = build_dataset(VtkDatasetSource(raw, fast_config.dataset), repo, fast_config, tmp_path / "meta")
    assert summary["n_sequences_stored"] == 0 and repo.sequence_ids() == []
    codes = {i["code"] for i in summary["validation"]["MRI1_EE_left"]["issues"]}
    assert {"corrupt_files", "missing_frames"} <= codes


def test_experiment_outputs_and_baseline_comparison(trained) -> None:  # type: ignore[no-untyped-def]
    cfg, _, run_dir = trained
    fold_dir = run_dir / "MRI1_EE_left" / "fold_1"
    metrics = json.loads((fold_dir / "metrics.json").read_text())
    assert set(metrics["models"]) == {"persistence", "constant_velocity", "pca_lstm"}
    for m in metrics["models"].values():
        assert len(m["rmse"]) == cfg.windows.prediction_steps and all(np.isfinite(m["rmse"]))
        assert m["volume_relative_error"] is not None  # closed synthetic surface
    assert metrics["pca_reconstruction_rmse"] < 1.0 and metrics["inference_windows_per_second"] > 0
    split = json.loads((fold_dir / "split.json").read_text())
    assert not set(range(*split["test"][0])) & {f for a, b in split["train"] for f in range(a, b)}
    assert (run_dir / "results.parquet").exists() and (run_dir / "experiment.json").exists()
    exp = json.loads((run_dir / "experiment.json").read_text())
    assert exp["seed"] == cfg.training.seed and exp["dataset_fingerprint"] and "torch" in exp["software"]


def test_loso_is_refused_without_correspondence(built) -> None:  # type: ignore[no-untyped-def]
    from lung_motion_prediction.application.preprocessing.splitting import CorrespondenceError

    cfg, repo, _ = built
    loso = cfg.model_copy(update={"split": cfg.split.model_copy(update={"strategy": "loso"})})
    with pytest.raises(CorrespondenceError):
        run_experiment(loso, repo, build_training_backend(loso), ROOT)


def test_export_validates_onnx_and_inference_engine_is_independent(trained, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    cfg, repo, run_dir = trained
    artifact = export_from_run(
        cfg, run_dir, "MRI1_EE_left", 1, "0.1.0", ROOT, output_root=tmp_path / "exports"
    )
    expected = {
        "model.onnx",
        "model.pt",
        "preprocessing.npz",
        "pca_components.npy",
        "pca_mean.npy",
        "mesh_topology.npz",
        "reference_geometry.npy",
        "config.json",
        "metadata.json",
        "metrics.json",
        "manifest.json",
        "README.md",
    }
    assert {p.name for p in artifact.iterdir()} == expected
    meta = json.loads((artifact / "metadata.json").read_text())
    assert (meta["research_only"], meta["clinical_validation"], meta["autonomous_surgery_supported"]) == (
        True,
        False,
        False,
    )
    manifest = json.loads((artifact / "manifest.json").read_text())
    assert (
        manifest["contract"]["onnx_validation"]["passed"] is True
        and "sha256" in manifest["files"]["model.onnx"]
    )

    frames = repo.read_frames("MRI1_EE_left", 30, 60)
    standalone = tmp_path / "moved"  # inference must not need the dataset or the original location
    shutil.copytree(artifact, standalone)
    shutil.rmtree(cfg.paths.processed_dir)
    predictor = LungMotionPredictor.load(standalone)
    pred = predictor.predict(frames[:20], horizon=2)
    assert pred.future_positions.shape == (2, frames.shape[1], 3) and pred.latency_ms > 0
    assert np.allclose(pred.future_positions, frames[19][None] + pred.displacements, atol=1e-3)
    assert pred.horizon_seconds() == pytest.approx(2 / 2.25)
    out = predictor.export_mesh(pred, 1, tmp_path / "step1.vtp")
    assert out.exists()
    from lung_motion_prediction.infrastructure.datasets.vtk_reader import read_vtk_mesh

    mesh = read_vtk_mesh(out)
    assert mesh.n_points == predictor.contract.n_surface_points and mesh.n_faces == predictor.faces.shape[0]  # type: ignore[union-attr]

    with pytest.raises(InvalidInputError, match="vertices"):
        predictor.predict(frames[:20, :-1])
    with pytest.raises(InvalidInputError, match="at least"):
        predictor.predict(frames[:3])
    with pytest.raises(InvalidInputError, match="NaN"):
        bad = frames[:20].copy()
        bad[0, 0, 0] = np.nan
        predictor.predict(bad)
    with pytest.raises(InvalidInputError, match="horizon"):
        predictor.predict(frames[:20], horizon=99)
    with pytest.raises(InvalidInputError, match="far from the reference"):
        predictor.predict(frames[:20] + 10_000.0)
    with pytest.raises(InvalidInputError, match="shape"):
        predictor.predict(frames[0])

    (standalone / "pca_mean.npy").write_bytes((standalone / "pca_mean.npy").read_bytes() + b"x")
    with pytest.raises(ArtifactError, match="checksum"):
        LungMotionPredictor.load(standalone)
    with pytest.raises(ArtifactError):
        LungMotionPredictor.load(tmp_path / "missing")


def test_onnx_parity_check_detects_a_different_model(trained, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    import torch

    from lung_motion_prediction.infrastructure.machine_learning.trainer import build_model
    from lung_motion_prediction.infrastructure.serialization.checkpoint import load_checkpoint
    from lung_motion_prediction.infrastructure.serialization.onnx_exporter import export_onnx

    cfg, _, run_dir = trained
    k = cfg.pca.n_components
    model = build_model(cfg.model, k, cfg.windows.prediction_steps)
    model.load_state_dict(load_checkpoint(run_dir / "MRI1_EE_left/fold_1/best.pt")["model"])
    export_onnx(model, cfg.windows.input_steps, k, tmp_path / "m.onnx")
    x = np.random.default_rng(0).standard_normal((16, cfg.windows.input_steps, k)).astype(np.float32)
    assert verify_onnx_parity(model, tmp_path / "m.onnx", x).passed
    other = build_model(cfg.model, k, cfg.windows.prediction_steps)
    with torch.no_grad():
        for p in other.parameters():
            p.add_(0.5)
    with pytest.raises(OnnxParityError):
        verify_onnx_parity(other, tmp_path / "m.onnx", x)
    with pytest.raises(OnnxParityError):
        verify_onnx_parity(
            build_model(cfg.model, k, cfg.windows.prediction_steps + 1), tmp_path / "m.onnx", x
        )


def test_failed_export_leaves_no_partial_artifact(trained, tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from lung_motion_prediction.infrastructure.serialization import artifact_exporter as ae

    cfg, _, run_dir = trained

    class Failed:
        passed, max_abs_diff, max_rel_diff, atol, rtol, n_samples = False, 1.0, 1.0, 1e-4, 1e-3, 1

    monkeypatch.setattr(ae, "verify_onnx_parity", lambda *a, **k: Failed())
    with pytest.raises(OnnxParityError):
        export_from_run(cfg, run_dir, "MRI1_EE_left", 1, "0.1.0", ROOT, output_root=tmp_path / "exports")
    assert not list((tmp_path / "exports").rglob("*.onnx"))
    assert not list((tmp_path / "exports").rglob("manifest.json"))


@pytest.mark.real_dataset
def test_real_dataset_discovery_and_validation() -> None:
    from lung_motion_prediction.config import DatasetConfig

    raw = ROOT.parent / "4DMRI_moving_lung_meshes-v1.0.0"
    if not raw.exists():
        pytest.skip("real dataset not present")
    source = VtkDatasetSource(raw, DatasetConfig(reference_phases=["EndExhalation", "EndInhalation"]))
    descriptors = source.discover()
    assert len(descriptors) == 20 and all(len(d.frame_paths) == 1500 for d in descriptors)
    assert source.documented_frame_rate_hz() == 2.25
