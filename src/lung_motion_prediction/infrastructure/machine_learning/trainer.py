"""Training loop: CPU / single GPU / DDP, AMP, scheduling, early stopping, checkpoints, resume."""

from __future__ import annotations

import copy
import logging
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn
from torch.utils.data import DataLoader, DistributedSampler, TensorDataset

from lung_motion_prediction.config import ModelConfig, TrainingConfig
from lung_motion_prediction.infrastructure.hpc.device_manager import DistributedInfo
from lung_motion_prediction.infrastructure.hpc.distributed_training import all_reduce_sum, wrap_ddp
from lung_motion_prediction.infrastructure.machine_learning.losses import physical_weights, weighted_mse
from lung_motion_prediction.infrastructure.machine_learning.models.recurrent import RecurrentForecaster
from lung_motion_prediction.infrastructure.serialization.checkpoint import load_checkpoint, save_checkpoint

logger = logging.getLogger(__name__)
FloatArray = NDArray[np.floating]


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)  # noqa: NPY002 - seeds third-party code using the global RNG
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False


@dataclass(slots=True)
class TrainResult:
    best_val_loss: float
    best_epoch: int
    epochs_run: int
    stopped_early: bool
    resumed_from_epoch: int | None
    train_seconds: float
    peak_gpu_memory_bytes: int
    history: list[dict[str, float]] = field(default_factory=list)
    model_state: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        out = asdict(self)
        out.pop("model_state")
        out.pop("history")
        return out


def build_model(model_cfg: ModelConfig, n_components: int, prediction_steps: int) -> RecurrentForecaster:
    return RecurrentForecaster(
        n_components,
        prediction_steps,
        model_cfg.hidden_dim,
        model_cfg.num_layers,
        model_cfg.dropout,
        model_cfg.architecture,
    )


class Trainer:
    def __init__(
        self,
        model_cfg: ModelConfig,
        train_cfg: TrainingConfig,
        n_components: int,
        prediction_steps: int,
        device: str,
        dist_info: DistributedInfo | None = None,
    ) -> None:
        self.model_cfg, self.cfg = model_cfg, train_cfg
        self.n_components, self.prediction_steps = n_components, prediction_steps
        self.device = device
        self.dist = dist_info or DistributedInfo()
        self.model = build_model(model_cfg, n_components, prediction_steps).to(device)
        self._amp_dtype = self._resolve_amp()

    def _resolve_amp(self) -> torch.dtype | None:
        if self.cfg.precision == "fp32":
            return None
        if not self.device.startswith("cuda"):
            logger.warning("precision=%s ignored on %s; using fp32", self.cfg.precision, self.device)
            return None
        return torch.float16 if self.cfg.precision == "fp16" else torch.bfloat16

    def make_loader(self, x: FloatArray, y: FloatArray, train: bool) -> DataLoader[Any]:
        ds = TensorDataset(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(y, dtype=torch.float32))
        sampler = (
            DistributedSampler(
                ds, self.dist.world_size, self.dist.rank, shuffle=train, seed=self.cfg.seed, drop_last=False
            )
            if self.dist.is_distributed
            else None
        )
        workers = self.cfg.num_workers
        generator = torch.Generator().manual_seed(self.cfg.seed)
        return DataLoader(
            ds,
            batch_size=self.cfg.batch_size,
            shuffle=train and sampler is None,
            sampler=sampler,
            num_workers=workers,
            pin_memory=self.cfg.pin_memory and self.device.startswith("cuda"),
            persistent_workers=self.cfg.persistent_workers and workers > 0,
            prefetch_factor=self.cfg.prefetch_factor if workers > 0 else None,
            generator=generator,
            drop_last=False,
        )

    def _make_scheduler(self, optimizer: torch.optim.Optimizer) -> Any:
        if self.cfg.scheduler == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=self.cfg.scheduler_patience)
        if self.cfg.scheduler == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.cfg.epochs)
        return None

    def fit(
        self,
        train: tuple[FloatArray, FloatArray],
        val: tuple[FloatArray, FloatArray],
        scale: FloatArray,
        checkpoint_dir: Path | None = None,
        resume: bool = False,
        max_epochs: int | None = None,
    ) -> TrainResult:
        """Train on standardised windows. ``scale`` is the per-component std used for the
        physically weighted loss. Only rank 0 writes checkpoints."""
        cfg = self.cfg
        weights = physical_weights(scale) if cfg.loss_weighting == "physical" else None
        train_loader, val_loader = self.make_loader(*train, train=True), self.make_loader(*val, train=False)
        net = wrap_ddp(self.model, self.device)
        optimizer = torch.optim.AdamW(net.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        scheduler = self._make_scheduler(optimizer)
        scaler = torch.amp.GradScaler("cuda", enabled=self._amp_dtype == torch.float16)

        history: list[dict[str, float]] = []
        best_val, best_epoch, best_state = float("inf"), -1, copy.deepcopy(self.model.state_dict())
        start_epoch, stale, resumed_from = 0, 0, None
        last_path = checkpoint_dir / "last.pt" if checkpoint_dir else None
        if resume and last_path is not None and last_path.exists():
            ck = load_checkpoint(last_path, self.device)
            self.model.load_state_dict(ck["model"])
            optimizer.load_state_dict(ck["optimizer"])
            if scheduler is not None and ck.get("scheduler"):
                scheduler.load_state_dict(ck["scheduler"])
            history, best_val, best_epoch = ck["history"], ck["best_val"], ck["best_epoch"]
            best_state, stale, start_epoch = ck["best_state"], ck["stale"], ck["epoch"] + 1
            resumed_from = ck["epoch"]
            logger.info("Resumed from epoch %d", resumed_from)

        n_epochs = min(cfg.epochs, max_epochs) if max_epochs else cfg.epochs
        started = time.perf_counter()
        peak_mem, stopped_early, epoch = 0, False, start_epoch - 1
        use_cuda = self.device.startswith("cuda")
        try:
            for epoch in range(start_epoch, n_epochs):
                if isinstance(train_loader.sampler, DistributedSampler):
                    train_loader.sampler.set_epoch(epoch)
                if use_cuda:
                    torch.cuda.reset_peak_memory_stats(self.device)
                t_epoch = time.perf_counter()
                train_loss = self._run_epoch(net, train_loader, weights, optimizer, scaler)
                val_loss = self._run_epoch(net, val_loader, weights, None, scaler)
                if use_cuda:
                    peak_mem = max(peak_mem, torch.cuda.max_memory_allocated(self.device))
                if scheduler is not None:
                    scheduler.step(val_loss) if cfg.scheduler == "plateau" else scheduler.step()
                history.append(
                    {
                        "epoch": epoch,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "lr": optimizer.param_groups[0]["lr"],
                        "epoch_seconds": time.perf_counter() - t_epoch,
                        "gpu_peak_bytes": float(peak_mem),
                    }
                )
                if val_loss < best_val:
                    best_val, best_epoch, stale = val_loss, epoch, 0
                    best_state = copy.deepcopy(self.model.state_dict())
                else:
                    stale += 1
                if self.dist.is_main and last_path is not None:
                    save_checkpoint(
                        last_path,
                        {
                            "model": self.model.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "scheduler": scheduler.state_dict() if scheduler else None,
                            "epoch": epoch,
                            "history": history,
                            "best_val": best_val,
                            "best_epoch": best_epoch,
                            "best_state": best_state,
                            "stale": stale,
                        },
                    )
                if stale >= cfg.early_stopping_patience:
                    stopped_early = True
                    logger.info("Early stopping at epoch %d (best %d)", epoch, best_epoch)
                    break
        except torch.cuda.OutOfMemoryError:
            logger.error("CUDA out of memory: reduce training.batch_size or model.hidden_dim")
            raise
        except FloatingPointError:
            logger.error("Non-finite loss; last good checkpoint is in %s", checkpoint_dir)
            raise

        self.model.load_state_dict(best_state)
        if self.dist.is_main and checkpoint_dir is not None:
            save_checkpoint(
                checkpoint_dir / "best.pt", {"model": best_state, "epoch": best_epoch, "best_val": best_val}
            )
        return TrainResult(
            best_val,
            best_epoch,
            len(history),
            stopped_early,
            resumed_from,
            time.perf_counter() - started,
            peak_mem,
            history,
            best_state,
        )

    def _run_epoch(
        self,
        net: nn.Module,
        loader: DataLoader[Any],
        weights: torch.Tensor | None,
        optimizer: torch.optim.Optimizer | None,
        scaler: torch.amp.GradScaler,
    ) -> float:
        training = optimizer is not None
        net.train(training)
        total = torch.zeros(2, device=self.device, dtype=torch.float64)  # [loss_sum, count]
        with torch.set_grad_enabled(training):
            for xb, yb in loader:
                xb = xb.to(self.device, non_blocking=True)
                yb = yb.to(self.device, non_blocking=True)
                with torch.autocast(
                    self.device.split(":")[0], dtype=self._amp_dtype, enabled=self._amp_dtype is not None
                ):
                    loss = weighted_mse(net(xb).float(), yb, weights)
                if not torch.isfinite(loss):
                    raise FloatingPointError("non-finite loss")
                if optimizer is not None:
                    optimizer.zero_grad(set_to_none=True)
                    scaler.scale(loss).backward()
                    if self.cfg.grad_clip_norm:
                        scaler.unscale_(optimizer)
                        nn.utils.clip_grad_norm_(net.parameters(), self.cfg.grad_clip_norm)
                    scaler.step(optimizer)
                    scaler.update()
                total[0] += loss.detach().double() * xb.shape[0]
                total[1] += xb.shape[0]
        all_reduce_sum(total)
        return float(total[0] / total[1].clamp(min=1))

    @torch.no_grad()
    def predict(self, x: FloatArray, batch_size: int = 1024) -> NDArray[np.float32]:
        """Standardised windows -> standardised coefficient deltas (numpy in, numpy out)."""
        self.model.eval()
        outs = []
        for i in range(0, x.shape[0], batch_size):
            xb = torch.as_tensor(x[i : i + batch_size], dtype=torch.float32, device=self.device)
            outs.append(self.model(xb).float().cpu().numpy())
        return (
            np.concatenate(outs)
            if outs
            else np.empty((0, self.prediction_steps, self.n_components), np.float32)
        )


class TorchTrainedModel:
    """A fitted ``Trainer`` plus its ``TrainResult``; satisfies the ``TrainedModel`` protocol."""

    def __init__(self, trainer: Trainer, result: TrainResult) -> None:
        self.trainer, self.result = trainer, result

    def predict(self, x: FloatArray) -> NDArray[np.float32]:
        return self.trainer.predict(x)

    def summary(self) -> dict[str, Any]:
        return self.result.summary()

    @property
    def history(self) -> list[dict[str, float]]:
        return self.result.history

    @property
    def device(self) -> str:
        return self.trainer.device

    @property
    def architecture(self) -> str:
        return self.trainer.model_cfg.architecture
