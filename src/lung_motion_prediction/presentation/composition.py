"""Composition root: wires infrastructure implementations into application use cases."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from lung_motion_prediction.application.training.protocols import TrainedModel, TrainingBackend
from lung_motion_prediction.config import ProjectConfig
from lung_motion_prediction.domain.entities import PcaBasis
from lung_motion_prediction.infrastructure.datasets.zarr_repository import ZarrDatasetRepository
from lung_motion_prediction.infrastructure.hpc.device_manager import DistributedInfo, detect_hardware
from lung_motion_prediction.infrastructure.hpc.distributed_training import barrier, device_for_rank


def build_repository(cfg: ProjectConfig) -> ZarrDatasetRepository:
    return ZarrDatasetRepository(cfg.paths.processed_dir / "sequences.zarr", cfg.dataset.chunk_frames)


def build_training_backend(cfg: ProjectConfig, dist_info: DistributedInfo | None = None) -> TrainingBackend:
    """Torch/scikit-learn backend. ``dist_info`` is set when running under torchrun."""
    from lung_motion_prediction.infrastructure.machine_learning.dimensionality_reduction.pca import fit_pca
    from lung_motion_prediction.infrastructure.machine_learning.trainer import (
        TorchTrainedModel,
        Trainer,
        seed_everything,
    )

    info = dist_info or DistributedInfo()
    device = device_for_rank(cfg.hpc.device, info)

    def _fit_pca(positions: np.ndarray, k: int) -> PcaBasis:
        return fit_pca(positions, k, cfg.pca.svd_solver, cfg.training.seed)

    def _train(
        train: tuple[np.ndarray, np.ndarray],
        val: tuple[np.ndarray, np.ndarray],
        scale: np.ndarray,
        n_components: int,
        prediction_steps: int,
        checkpoint_dir: Path | None,
        resume: bool,
        max_epochs: int | None,
    ) -> TrainedModel:
        seed_everything(cfg.training.seed, cfg.training.deterministic)  # same init on every rank
        trainer = Trainer(cfg.model, cfg.training, n_components, prediction_steps, device, info)
        result = trainer.fit(train, val, scale, checkpoint_dir, resume, max_epochs)
        return TorchTrainedModel(trainer, result)

    train_fn: Callable[..., TrainedModel] = _train
    return TrainingBackend(
        fit_pca=_fit_pca,
        train=train_fn,
        is_main_process=lambda: info.is_main,
        barrier=barrier,
        environment=lambda: detect_hardware().to_dict(),
    )
