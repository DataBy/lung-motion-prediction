"""Detect the resources actually granted to this process (Slurm, cgroups, CUDA_VISIBLE_DEVICES)."""

from __future__ import annotations

import os
import platform
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

_SLURM_VARS = (
    "SLURM_JOB_ID",
    "SLURM_JOB_NAME",
    "SLURM_JOB_PARTITION",
    "SLURM_JOB_NODELIST",
    "SLURM_NNODES",
    "SLURM_NTASKS",
    "SLURM_NTASKS_PER_NODE",
    "SLURM_CPUS_PER_TASK",
    "SLURM_CPUS_ON_NODE",
    "SLURM_GPUS_ON_NODE",
    "SLURM_JOB_GPUS",
    "SLURM_MEM_PER_NODE",
    "SLURM_PROCID",
    "SLURM_LOCALID",
    "SLURM_NODEID",
)


def allocated_cpu_count() -> int:
    """CPUs this process may use: scheduler affinity, then Slurm, then cgroup quota."""
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    for var in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        if os.environ.get(var, "").isdigit():
            count = min(count, int(os.environ[var]))
            break
    quota = _cgroup_cpu_quota()
    return max(1, min(count, quota) if quota else count)


def _cgroup_cpu_quota() -> int | None:
    path = Path("/sys/fs/cgroup/cpu.max")
    try:
        quota, period = path.read_text().split()
        return max(1, int(int(quota) / int(period))) if quota != "max" else None
    except (OSError, ValueError):
        return None


def available_ram_bytes() -> int | None:
    """Memory limit of the cgroup if one is set, otherwise MemAvailable."""
    try:
        limit = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if limit.isdigit():
            return int(limit)
    except OSError:
        pass
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def cpu_model() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def on_login_node() -> bool:
    """Heuristic: no Slurm allocation but a Slurm client is installed."""
    if "SLURM_JOB_ID" in os.environ:
        return False
    try:
        return subprocess.run(["which", "sbatch"], capture_output=True, check=False).returncode == 0
    except OSError:
        return False


@dataclass(slots=True)
class DistributedInfo:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0


def distributed_info() -> DistributedInfo:
    """Read torchrun variables first, then Slurm's."""
    env = os.environ
    if "RANK" in env and "WORLD_SIZE" in env:
        return DistributedInfo(int(env["RANK"]), int(env.get("LOCAL_RANK", 0)), int(env["WORLD_SIZE"]))
    if "SLURM_PROCID" in env and int(env.get("SLURM_NTASKS", 1)) > 1:
        return DistributedInfo(
            int(env["SLURM_PROCID"]), int(env.get("SLURM_LOCALID", 0)), int(env["SLURM_NTASKS"])
        )
    return DistributedInfo()


@dataclass(slots=True)
class GpuInfo:
    index: int
    name: str
    total_memory_bytes: int
    free_memory_bytes: int | None = None


@dataclass(slots=True)
class HardwareReport:
    cpu_model: str
    physical_cpu_count: int | None
    allocated_cpus: int
    ram_available_bytes: int | None
    torch_version: str | None
    cuda_available: bool
    cuda_version: str | None
    gpus: list[GpuInfo] = field(default_factory=list)
    cuda_visible_devices: str | None = None
    slurm: dict[str, str] = field(default_factory=dict)
    distributed: DistributedInfo = field(default_factory=DistributedInfo)
    os_platform: str = field(default_factory=platform.platform)
    python_version: str = field(default_factory=platform.python_version)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_hardware() -> HardwareReport:
    """Only GPUs visible to this process (CUDA_VISIBLE_DEVICES is honoured by torch) are listed."""
    torch_version: str | None = None
    cuda_available = False
    cuda_version: str | None = None
    gpus: list[GpuInfo] = []
    try:
        import torch

        torch_version = torch.__version__
        cuda_version = torch.version.cuda
        cuda_available = torch.cuda.is_available()
        if cuda_available:
            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                free, _ = torch.cuda.mem_get_info(i)
                gpus.append(GpuInfo(i, props.name, int(props.total_memory), int(free)))
    except ImportError:
        pass
    return HardwareReport(
        cpu_model=cpu_model(),
        physical_cpu_count=os.cpu_count(),
        allocated_cpus=allocated_cpu_count(),
        ram_available_bytes=available_ram_bytes(),
        torch_version=torch_version,
        cuda_available=cuda_available,
        cuda_version=cuda_version,
        gpus=gpus,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        slurm={k: os.environ[k] for k in _SLURM_VARS if k in os.environ},
        distributed=distributed_info(),
    )


def select_device(preference: str = "auto", local_rank: int = 0) -> str:
    """Return a torch device string, falling back to CPU when CUDA is unavailable."""
    import torch

    if preference == "cpu" or (preference == "auto" and not torch.cuda.is_available()):
        return "cpu"
    if not torch.cuda.is_available():
        raise RuntimeError("device='cuda' requested but CUDA is not available")
    return f"cuda:{local_rank % torch.cuda.device_count()}"


def format_bytes(n: int | None) -> str:
    if n is None:
        return "unknown"
    return f"{n / 2**30:.1f} GiB"
