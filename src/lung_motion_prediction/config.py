"""Typed project configuration, loaded from YAML files plus environment overrides.

The same code runs locally and on an HPC cluster: only YAML values and ``LMP_*`` environment
variables change.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field

ENV_OVERRIDES: dict[str, tuple[str, str]] = {
    "LMP_RAW_DATA_DIR": ("paths", "raw_dir"),
    "LMP_PROCESSED_DIR": ("paths", "processed_dir"),
    "LMP_METADATA_DIR": ("paths", "metadata_dir"),
    "LMP_ARTIFACT_DIR": ("paths", "artifact_dir"),
    "LMP_EXPERIMENT_DIR": ("paths", "experiment_dir"),
}


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PathsConfig(_Section):
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    metadata_dir: Path = Path("data/metadata")
    artifact_dir: Path = Path("artifacts")
    experiment_dir: Path = Path("experiments")


class ReferenceState(_Section):
    state: int
    left_volume_ml: float
    right_volume_ml: float


class DatasetConfig(_Section):
    reference_phases: list[Literal["EndExhalation", "EndInhalation"]] = ["EndExhalation"]
    sides: list[Literal["Left", "Right"]] = ["Left", "Right"]
    subjects: list[str] | None = None
    storage_dtype: Literal["float32", "float64"] = "float32"
    # None -> read from the dataset README when it documents one; never invented.
    frame_rate_hz: float | None = None
    spatial_units: str | None = None
    coordinate_system: str | None = None
    units_tolerance: float = 0.05
    # Documented values (dataset README, Table 1) used to verify spatial units.
    documented_references: dict[str, dict[str, ReferenceState]] = Field(default_factory=dict)
    max_step_to_extent_ratio: float = 0.05
    n_workers: int = 1
    parallel_backend: Literal["sequential", "processes", "dask"] = "sequential"
    chunk_frames: int = 256


class WindowConfig(_Section):
    input_steps: int = 16
    prediction_steps: int = 4
    stride: int = 1


class SplitConfig(_Section):
    strategy: Literal["blocked_cv", "loso"] = "blocked_cv"
    n_folds: int = 5
    val_fraction_of_train: float = 0.15
    # LOSO is only allowed after a verified cross-subject registration; see docs/dataset.md.
    cross_subject_correspondence_verified: bool = False


class PcaConfig(_Section):
    n_components: int = 16
    min_explained_variance: float | None = None
    svd_solver: Literal["full", "randomized"] = "full"


class ModelConfig(_Section):
    architecture: Literal["lstm", "gru"] = "lstm"
    hidden_dim: int = 128
    num_layers: int = 2
    dropout: float = 0.1


class TrainingConfig(_Section):
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 64
    epochs: int = 100
    early_stopping_patience: int = 15
    grad_clip_norm: float | None = 1.0
    scheduler: Literal["none", "plateau", "cosine"] = "plateau"
    scheduler_patience: int = 5
    precision: Literal["fp32", "fp16", "bf16"] = "fp32"
    seed: int = 42
    num_workers: int = 0
    pin_memory: bool = True
    persistent_workers: bool = False
    prefetch_factor: int = 2
    loss_weighting: Literal["physical", "normalized"] = "physical"
    deterministic: bool = False


class HpcConfig(_Section):
    device: Literal["auto", "cpu", "cuda"] = "auto"
    distributed_backend: Literal["auto", "nccl", "gloo"] = "auto"
    torchrun_nproc_per_node: int | None = None
    allow_login_node: bool = False
    dask_threads_per_worker: int = 1


class ProjectConfig(_Section):
    paths: PathsConfig = PathsConfig()
    dataset: DatasetConfig = DatasetConfig()
    windows: WindowConfig = WindowConfig()
    split: SplitConfig = SplitConfig()
    pca: PcaConfig = PcaConfig()
    model: ModelConfig = ModelConfig()
    training: TrainingConfig = TrainingConfig()
    hpc: HpcConfig = HpcConfig()

    def resolve_paths(self, root: Path) -> ProjectConfig:
        """Return a copy whose relative paths are anchored at ``root``."""
        resolved = {k: (root / v if not v.is_absolute() else v) for k, v in self.paths}
        return self.model_copy(update={"paths": PathsConfig(**resolved)})


def _deep_merge(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(
    *files: Path | str,
    overrides: dict[str, Any] | None = None,
    root: Path | None = None,
    environ: dict[str, str] | None = None,
) -> ProjectConfig:
    """Merge YAML files left to right, then ``LMP_*`` environment variables, then ``overrides``."""
    merged: dict[str, Any] = {}
    for file in files:
        with open(file, encoding="utf-8") as handle:
            merged = _deep_merge(merged, yaml.safe_load(handle) or {})
    env = os.environ if environ is None else environ
    for var, (section, key) in ENV_OVERRIDES.items():
        if env.get(var):
            merged = _deep_merge(merged, {section: {key: env[var]}})
    if overrides:
        merged = _deep_merge(merged, overrides)
    config = ProjectConfig.model_validate(merged)
    return config.resolve_paths(root) if root is not None else config
