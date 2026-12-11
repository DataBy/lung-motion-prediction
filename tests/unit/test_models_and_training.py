from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from lung_motion_prediction.config import ModelConfig, TrainingConfig
from lung_motion_prediction.infrastructure.machine_learning.losses import physical_weights, weighted_mse
from lung_motion_prediction.infrastructure.machine_learning.models.persistence import (
    ConstantVelocityModel,
    PersistenceModel,
)
from lung_motion_prediction.infrastructure.machine_learning.models.recurrent import RecurrentForecaster
from lung_motion_prediction.infrastructure.machine_learning.trainer import Trainer, seed_everything
from lung_motion_prediction.infrastructure.serialization.checkpoint import load_checkpoint, save_checkpoint


@pytest.mark.parametrize("arch", ["lstm", "gru"])
def test_model_input_output_shapes(arch: str) -> None:
    model = RecurrentForecaster(6, 4, hidden_dim=12, num_layers=2, dropout=0.1, architecture=arch)
    out = model(torch.zeros(5, 9, 6))
    assert out.shape == (5, 4, 6)
    with pytest.raises(ValueError):
        RecurrentForecaster(6, 4, architecture="transformer")


def test_physical_weighted_loss_equals_coordinate_mse_for_orthonormal_pca() -> None:
    rng = np.random.default_rng(0)
    scale = np.array([4.0, 2.0, 0.5])
    pred, target = rng.normal(size=(7, 2, 3)), rng.normal(size=(7, 2, 3))
    w = physical_weights(scale)
    loss = weighted_mse(torch.tensor(pred), torch.tensor(target), w.double()).item()
    coordinate = (((pred - target) * scale) ** 2).mean() / (scale**2).mean()
    assert loss == pytest.approx(coordinate, rel=1e-5)
    assert weighted_mse(torch.tensor(pred), torch.tensor(pred)).item() == 0.0


def test_baselines(sequence) -> None:  # type: ignore[no-untyped-def]
    frames = sequence.positions[:10]
    p = PersistenceModel().predict(frames, 3)
    assert p.future_positions.shape == (3, sequence.n_vertices, 3) and np.all(p.displacements == 0)
    assert np.allclose(p.future_positions[2], frames[-1])
    c = ConstantVelocityModel(0.44).predict(frames, 3)
    v = frames[-1].astype(np.float64) - frames[-2]
    assert np.allclose(c.displacements[2], 3 * v)
    assert c.horizon_seconds() == pytest.approx(3 * 0.44)
    with pytest.raises(ValueError):
        ConstantVelocityModel().predict(frames[:1], 1)


def _toy_data(n: int = 128) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(1)
    t = rng.uniform(0, 2 * np.pi, n)
    steps = np.arange(6)[None, :, None] * 0.3
    x = np.sin(t[:, None, None] + steps) * np.ones((1, 1, 3))
    y = np.sin(t[:, None, None] + 6 * 0.3 + np.arange(2)[None, :, None] * 0.3) * np.ones((1, 1, 3))
    d = (y - x[:, -1:, :]).astype(np.float32)
    return (x.astype(np.float32), d), (x[:32].astype(np.float32), d[:32])


def _trainer(**over: object) -> Trainer:
    seed_everything(0)
    cfg = TrainingConfig(epochs=4, batch_size=32, early_stopping_patience=10, **over)  # type: ignore[arg-type]
    return Trainer(ModelConfig(hidden_dim=8, num_layers=1, dropout=0.0), cfg, 3, 2, "cpu")


def test_training_smoke_reduces_loss_and_records_history(tmp_path: Path) -> None:
    train, val = _toy_data()
    result = _trainer(learning_rate=1e-2).fit(train, val, np.ones(3), tmp_path)
    assert result.epochs_run == 4 and np.isfinite(result.best_val_loss)
    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]
    assert {"train_loss", "val_loss", "lr", "epoch_seconds"} <= set(result.history[0])
    assert (tmp_path / "last.pt").exists() and (tmp_path / "best.pt").exists()


def test_checkpoint_roundtrip_and_resume(tmp_path: Path) -> None:
    train, val = _toy_data()
    first = _trainer()
    first.fit(train, val, np.ones(3), tmp_path, max_epochs=2)
    ck = load_checkpoint(tmp_path / "last.pt")
    assert ck["epoch"] == 1 and len(ck["history"]) == 2
    resumed = _trainer()
    result = resumed.fit(train, val, np.ones(3), tmp_path, resume=True)
    assert result.resumed_from_epoch == 1 and result.epochs_run == 4
    assert [h["epoch"] for h in result.history] == [0, 1, 2, 3]


def test_checkpoint_save_is_atomic_and_missing_file_is_reported(tmp_path: Path) -> None:
    save_checkpoint(tmp_path / "a" / "x.pt", {"v": torch.arange(3)})
    assert not list(tmp_path.glob("a/*.tmp"))
    assert torch.equal(load_checkpoint(tmp_path / "a" / "x.pt")["v"], torch.arange(3))
    with pytest.raises(FileNotFoundError):
        load_checkpoint(tmp_path / "none.pt")


def test_early_stopping_and_nonfinite_loss(tmp_path: Path) -> None:
    train, val = _toy_data()
    cfg = TrainingConfig(epochs=50, batch_size=32, early_stopping_patience=1, learning_rate=5.0)
    trainer = Trainer(ModelConfig(hidden_dim=8, num_layers=1, dropout=0.0), cfg, 3, 2, "cpu")
    result = trainer.fit(train, val, np.ones(3))
    assert result.stopped_early and result.epochs_run < 50
    bad = (train[0] * np.nan, train[1])
    with pytest.raises(FloatingPointError):
        _trainer().fit(bad, val, np.ones(3))


def test_amp_request_falls_back_to_fp32_on_cpu() -> None:
    assert _trainer(precision="bf16")._amp_dtype is None


@pytest.mark.gpu
def test_training_on_gpu_smoke() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    train, val = _toy_data()
    cfg = TrainingConfig(epochs=2, batch_size=32, precision="fp16")
    trainer = Trainer(ModelConfig(hidden_dim=8, num_layers=1, dropout=0.0), cfg, 3, 2, "cuda:0")
    result = trainer.fit(train, val, np.ones(3))
    assert result.peak_gpu_memory_bytes > 0 and np.isfinite(result.best_val_loss)
