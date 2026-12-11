"""Run under torchrun: two CPU ranks train a tiny model with DDP and must agree on the weights."""

import sys

import numpy as np
import torch
import torch.distributed as dist

from lung_motion_prediction.config import ModelConfig, TrainingConfig
from lung_motion_prediction.infrastructure.hpc.distributed_training import distributed_session
from lung_motion_prediction.infrastructure.machine_learning.trainer import Trainer, seed_everything

with distributed_session("gloo") as info:
    assert info.world_size == 2, info
    seed_everything(0)
    rng = np.random.default_rng(0)
    x = rng.standard_normal((64, 6, 3)).astype(np.float32)
    y = rng.standard_normal((64, 2, 3)).astype(np.float32)
    trainer = Trainer(
        ModelConfig(hidden_dim=8, num_layers=1, dropout=0.0),
        TrainingConfig(epochs=2, batch_size=16),
        3,
        2,
        "cpu",
        info,
    )
    result = trainer.fit((x, y), (x[:16], y[:16]), np.ones(3))
    flat = torch.cat([p.detach().flatten() for p in trainer.model.parameters()])
    gathered = [torch.zeros_like(flat) for _ in range(2)]
    dist.all_gather(gathered, flat)
    assert torch.allclose(gathered[0], gathered[1]), "ranks diverged"
    assert np.isfinite(result.best_val_loss)
    if info.is_main:
        print("DDP_OK")
    sys.stdout.flush()
