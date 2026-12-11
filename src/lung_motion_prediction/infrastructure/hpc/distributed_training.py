"""PyTorch DDP helpers. Launch with ``torchrun``; never spawn ranks inside a Jupyter kernel."""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Iterator
from datetime import timedelta

import torch
import torch.distributed as dist
from torch import nn

from lung_motion_prediction.infrastructure.hpc.device_manager import (
    DistributedInfo,
    distributed_info,
    select_device,
)

logger = logging.getLogger(__name__)


def init_distributed(backend: str = "auto", timeout_s: int = 1800) -> DistributedInfo:
    """Initialise the default process group when ``world_size > 1``; otherwise a no-op."""
    info = distributed_info()
    if not info.is_distributed or dist.is_initialized():
        return info
    for var in ("MASTER_ADDR", "MASTER_PORT"):
        if var not in os.environ:
            raise RuntimeError(f"{var} is not set; launch with torchrun or set it in the sbatch script")
    resolved = ("nccl" if torch.cuda.is_available() else "gloo") if backend == "auto" else backend
    if torch.cuda.is_available():
        torch.cuda.set_device(info.local_rank % torch.cuda.device_count())
    os.environ.setdefault("RANK", str(info.rank))
    os.environ.setdefault("WORLD_SIZE", str(info.world_size))
    dist.init_process_group(resolved, timeout=timedelta(seconds=timeout_s))
    logger.info("DDP initialised: rank %d/%d backend=%s", info.rank, info.world_size, resolved)
    return info


def cleanup_distributed() -> None:
    if dist.is_initialized():
        dist.destroy_process_group()


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def all_reduce_sum(values: torch.Tensor) -> torch.Tensor:
    if dist.is_initialized():
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return values


def wrap_ddp(model: nn.Module, device: str) -> nn.Module:
    if not dist.is_initialized():
        return model
    if device.startswith("cuda"):
        index = torch.device(device).index
        return nn.parallel.DistributedDataParallel(model, device_ids=[index], output_device=index)
    return nn.parallel.DistributedDataParallel(model)


def device_for_rank(preference: str, info: DistributedInfo) -> str:
    return select_device(preference, info.local_rank)


@contextlib.contextmanager
def distributed_session(backend: str = "auto") -> Iterator[DistributedInfo]:
    info = init_distributed(backend)
    try:
        yield info
    finally:
        cleanup_distributed()
