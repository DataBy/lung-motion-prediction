"""Reproducible benchmarks. Each stage is measured separately; stages that need hardware that is
absent (CUDA, multi-node) are recorded as *skipped*, never estimated.

    uv run python scripts/benchmark.py --n-files 300 --repeats 5 --workers 1 2 4
    torchrun --nproc_per_node=2 scripts/benchmark.py --stages comm   # inter-process communication
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np

from lung_motion_prediction.application.feature_extraction import kinematics
from lung_motion_prediction.config import load_config
from lung_motion_prediction.infrastructure.datasets.dataset_scanner import VtkDatasetSource
from lung_motion_prediction.infrastructure.datasets.vtk_reader import read_vtk_mesh
from lung_motion_prediction.infrastructure.datasets.zarr_repository import ZarrDatasetRepository
from lung_motion_prediction.infrastructure.hpc.benchmarking import (
    BenchmarkResult,
    add_scaling_columns,
    skipped,
    time_callable,
    write_results,
)
from lung_motion_prediction.infrastructure.hpc.device_manager import detect_hardware
from lung_motion_prediction.infrastructure.hpc.parallel_processing import parallel_map

ROOT = Path(__file__).resolve().parents[1]


def _parse(path: Path) -> int:
    return read_vtk_mesh(path).n_points


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", nargs="+", default=["configs/default.yaml", "configs/training.yaml"])
    ap.add_argument("--n-files", type=int, default=300)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--workers", type=int, nargs="+", default=[1, 2, 4])
    ap.add_argument("--stages", nargs="+", default=["io", "cpu", "gpu", "ml", "comm", "scaling"])
    ap.add_argument("--output", type=Path, default=ROOT / "benchmarks")
    args = ap.parse_args()

    cfg = load_config(*[ROOT / c for c in args.config], root=ROOT)
    hw = detect_hardware()
    results: list[BenchmarkResult] = []
    rep = {"repeats": args.repeats, "warmup": args.warmup}

    source = VtkDatasetSource(cfg.paths.raw_dir, cfg.dataset)
    if "io" in args.stages:
        results.append(time_callable("file_discovery", source.discover, **rep))
        descriptors = source.discover()
        files = list(descriptors[0].frame_paths[: args.n_files])
        results.append(
            time_callable(
                "disk_read_bytes", lambda: [p.read_bytes() for p in files], n_items=len(files), **rep
            )
        )
        results.append(
            time_callable("vtk_parse", lambda: [_parse(p) for p in files], n_items=len(files), **rep)
        )
        sequence = source.read_sequence(descriptors[0]).sequence
        assert sequence is not None
        with tempfile.TemporaryDirectory(
            dir=ROOT / "benchmarks" if (ROOT / "benchmarks").exists() else None
        ) as tmp:
            repo = ZarrDatasetRepository(Path(tmp) / "bench.zarr", cfg.dataset.chunk_frames)
            results.append(
                time_callable(
                    "zarr_write_sequence",
                    lambda: repo.write_sequence(sequence),
                    n_items=sequence.n_frames,
                    **rep,
                )
            )
            results.append(
                time_callable(
                    "zarr_read_sequence",
                    lambda: repo.read_frames(sequence.sequence_id, 0, sequence.n_frames),
                    n_items=sequence.n_frames,
                    **rep,
                )
            )
            results.append(
                time_callable(
                    "npy_write",
                    lambda: np.save(Path(tmp) / "x.npy", sequence.positions),
                    n_items=sequence.n_frames,
                    **rep,
                )
            )

    if "cpu" in args.stages:
        seq = source.read_sequence(source.discover()[0]).sequence
        assert seq is not None
        pos = seq.positions
        times = seq.frame_indices.astype(np.float64)
        results.append(
            time_callable(
                "kernel_displacement_magnitude_numpy",
                lambda: kinematics.displacement_magnitude(kinematics.displacement(pos)),
                category="kernel",
                n_items=pos.shape[0],
                **rep,
            )
        )
        results.append(
            time_callable(
                "kernel_velocity_numpy",
                lambda: kinematics.velocity(pos, times),
                category="kernel",
                n_items=pos.shape[0],
                **rep,
            )
        )
        try:
            from lung_motion_prediction.infrastructure.hpc.kernels import numba_displacement_magnitude

            kernel = numba_displacement_magnitude()
            ref = pos[0].astype(np.float64)
            p64 = pos.astype(np.float64)
            results.append(
                time_callable(
                    "kernel_displacement_magnitude_numba",
                    lambda: kernel(p64, ref),
                    category="kernel",
                    n_items=pos.shape[0],
                    **rep,
                )
            )
        except ImportError:
            results.append(skipped("kernel_displacement_magnitude_numba", "kernel", "numba not installed"))

    gpu_ok = hw.cuda_available
    if "gpu" in args.stages:
        if gpu_ok:
            import torch

            x = torch.from_numpy(np.random.default_rng(0).standard_normal((4096, 16, 16)).astype(np.float32))
            xd = x.cuda()
            w = torch.randn(16, 16, device="cuda")
            results.append(
                time_callable(
                    "cpu_to_gpu_transfer",
                    lambda: x.cuda(),
                    category="kernel",
                    cuda=True,
                    n_items=x.shape[0],
                    **rep,
                )
            )
            results.append(
                time_callable(
                    "gpu_matmul", lambda: xd @ w, category="kernel", cuda=True, n_items=x.shape[0], **rep
                )
            )
            results.append(
                time_callable(
                    "gpu_to_cpu_transfer",
                    lambda: xd.cpu(),
                    category="kernel",
                    cuda=True,
                    n_items=x.shape[0],
                    **rep,
                )
            )
        else:
            for name in ("cpu_to_gpu_transfer", "gpu_matmul", "gpu_to_cpu_transfer"):
                results.append(skipped(name, "kernel", "CUDA not available"))

    if "ml" in args.stages:
        from lung_motion_prediction.config import TrainingConfig
        from lung_motion_prediction.infrastructure.machine_learning.trainer import Trainer

        k, steps = cfg.pca.n_components, cfg.windows.prediction_steps
        rng = np.random.default_rng(0)
        xs = rng.standard_normal((2048, cfg.windows.input_steps, k)).astype(np.float32)
        ys = rng.standard_normal((2048, steps, k)).astype(np.float32)
        device = "cuda:0" if gpu_ok else "cpu"
        tcfg = TrainingConfig(**{**cfg.training.model_dump(), "epochs": 1, "early_stopping_patience": 99})
        trainer = Trainer(cfg.model, tcfg, k, steps, device)
        scale = np.ones(k)
        results.append(
            time_callable(
                f"train_one_epoch_synthetic[{device}]",
                lambda: trainer.fit((xs, ys), (xs[:256], ys[:256]), scale),
                n_items=xs.shape[0],
                cuda=gpu_ok,
                **rep,
            )
        )
        results.append(
            time_callable(
                f"inference_synthetic[{device}]",
                lambda: trainer.predict(xs),
                n_items=xs.shape[0],
                cuda=gpu_ok,
                **rep,
            )
        )

    if "comm" in args.stages:
        if hw.distributed.is_distributed:
            import torch
            import torch.distributed as dist

            from lung_motion_prediction.infrastructure.hpc.distributed_training import init_distributed

            init_distributed(cfg.hpc.distributed_backend)
            dev = "cuda" if gpu_ok else "cpu"
            buf = torch.zeros(1 << 20, device=dev)
            results.append(
                time_callable(
                    "all_reduce_4MiB",
                    lambda: dist.all_reduce(buf),
                    category="kernel",
                    cuda=gpu_ok,
                    note=f"world_size={hw.distributed.world_size}",
                    **rep,
                )
            )
        else:
            results.append(skipped("all_reduce_4MiB", "kernel", "single process: launch with torchrun"))
        results.append(skipped("inter_node_communication", "kernel", "requires a multi-node allocation"))

    if "scaling" in args.stages:
        paths = [p for d in source.discover() for p in d.frame_paths[: args.n_files // 3]]
        scaling = [
            time_callable(
                f"parse_scaling_workers={w}",
                lambda w=w: parallel_map(_parse, paths, "processes", w),
                n_items=len(paths),
                n_workers=w,
                repeats=max(args.repeats // 2, 2),
                warmup=1,
                note="strong scaling, process pool, fixed problem size",
            )
            for w in args.workers
            if w <= hw.allocated_cpus
        ]
        add_scaling_columns(scaling, baseline_workers=min(args.workers))
        results.extend(scaling)

    from lung_motion_prediction.application.training.provenance import provenance

    stamp = __import__("time").strftime("bench_%Y%m%d_%H%M%S")
    paths_out = write_results(results, args.output / stamp, {"hardware": hw.to_dict(), **provenance(ROOT)})
    for r in results:
        t = (
            f"{r.mean_s * 1e3:10.2f} ms ± {r.std_s * 1e3:.2f}"
            if r.mean_s is not None
            else f"skipped ({r.note})"
        )
        print(f"{r.name:48s} [{r.category:10s}] {t}")
    print({k: str(v) for k, v in paths_out.items()})


if __name__ == "__main__":
    main()
