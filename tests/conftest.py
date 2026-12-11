from __future__ import annotations

from pathlib import Path

import pytest

from lung_motion_prediction.config import ProjectConfig, load_config
from lung_motion_prediction.domain.entities import MeshSequence
from tests.fixtures.synthetic import make_sequence

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def sequence() -> MeshSequence:
    return make_sequence()


@pytest.fixture
def fast_config(tmp_path: Path) -> ProjectConfig:
    """Tiny model and windows so a full train/evaluate/export cycle takes seconds on CPU."""
    overrides = {
        "paths": {
            "processed_dir": str(tmp_path / "processed"),
            "metadata_dir": str(tmp_path / "meta"),
            "artifact_dir": str(tmp_path / "artifacts"),
            "experiment_dir": str(tmp_path / "exp"),
        },
        "windows": {"input_steps": 8, "prediction_steps": 3, "stride": 1},
        "split": {"n_folds": 4, "val_fraction_of_train": 0.2},
        "pca": {"n_components": 4},
        "model": {"hidden_dim": 16, "num_layers": 1, "dropout": 0.0},
        "training": {"epochs": 3, "batch_size": 32, "early_stopping_patience": 5, "seed": 3},
        "hpc": {"device": "cpu"},
    }
    return load_config(
        ROOT / "configs/default.yaml",
        ROOT / "configs/training.yaml",
        overrides=overrides,
        root=tmp_path,
        environ={},
    )
