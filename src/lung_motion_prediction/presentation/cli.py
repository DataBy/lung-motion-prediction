"""Command-line interface. Each sub-command is a thin wrapper around an application use case."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from lung_motion_prediction.config import ProjectConfig, load_config

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CONFIGS = ("configs/default.yaml", "configs/training.yaml")


def _load(args: argparse.Namespace) -> ProjectConfig:
    files = [Path(f) if Path(f).is_absolute() else PROJECT_ROOT / f for f in (args.config or DEFAULT_CONFIGS)]
    return load_config(*files, root=PROJECT_ROOT)


def cmd_preprocess(args: argparse.Namespace) -> int:
    from lung_motion_prediction.application.ingestion.build_dataset import build_dataset
    from lung_motion_prediction.infrastructure.datasets.dataset_scanner import VtkDatasetSource
    from lung_motion_prediction.infrastructure.datasets.zarr_repository import ZarrDatasetRepository
    from lung_motion_prediction.infrastructure.hpc.parallel_processing import parallel_map

    cfg = _load(args)
    ds = cfg.dataset
    if args.all_phases:
        ds = ds.model_copy(update={"reference_phases": ["EndExhalation", "EndInhalation"]})
        cfg = cfg.model_copy(update={"dataset": ds})
    source = VtkDatasetSource(cfg.paths.raw_dir, ds)
    repo = ZarrDatasetRepository(cfg.paths.processed_dir / "sequences.zarr", ds.chunk_frames)

    def mapper(func, items):  # type: ignore[no-untyped-def]
        return parallel_map(func, items, ds.parallel_backend, ds.n_workers)

    summary = build_dataset(source, repo, cfg, cfg.paths.metadata_dir, mapper)
    brief = {
        k: summary[k]
        for k in (
            "n_sequences_discovered",
            "n_sequences_stored",
            "n_files",
            "n_files_ok",
            "fingerprint",
            "documented_frame_rate_hz",
            "processing_seconds",
        )
    }
    print(json.dumps(brief, indent=2))
    failed = [k for k, v in summary["validation"].items() if not v["passed"]]
    if failed:
        print(f"Validation failed for: {failed}", file=sys.stderr)
        return 2
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from lung_motion_prediction.application.training.run_experiment import run_experiment
    from lung_motion_prediction.infrastructure.hpc.device_manager import on_login_node
    from lung_motion_prediction.infrastructure.hpc.distributed_training import distributed_session
    from lung_motion_prediction.presentation.composition import (
        build_repository,
        build_training_backend,
    )

    cfg = _load(args)
    if on_login_node() and not cfg.hpc.allow_login_node:
        print(
            "Refusing to train on a login node (no SLURM_JOB_ID). Use salloc/sbatch, or set "
            "hpc.allow_login_node=true for tiny smoke tests.",
            file=sys.stderr,
        )
        return 3
    summary_path = cfg.paths.metadata_dir / "dataset_summary.json"
    fingerprint = json.loads(summary_path.read_text())["fingerprint"] if summary_path.exists() else None
    with distributed_session(cfg.hpc.distributed_backend) as info:
        result = run_experiment(
            cfg,
            build_repository(cfg),
            build_training_backend(cfg, info),
            PROJECT_ROOT,
            sequence_ids=args.sequence or None,
            folds=args.fold or None,
            output_dir=Path(args.output) if args.output else None,
            resume=args.resume,
            max_epochs=args.max_epochs,
            dataset_fingerprint=fingerprint,
        )
        if info.is_main:
            print(json.dumps(result["summary"], indent=2, default=str))
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from lung_motion_prediction.infrastructure.serialization.artifact_exporter import export_from_run

    cfg = _load(args)
    out = export_from_run(cfg, Path(args.run_dir), args.sequence, args.fold, args.version, PROJECT_ROOT)
    print(out)
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    import numpy as np

    from lung_motion_prediction.application.inference.predictor import LungMotionPredictor

    predictor = LungMotionPredictor.load(Path(args.artifact), device=args.device)
    frames = np.load(args.frames)
    prediction = predictor.predict(frames, horizon=args.horizon)
    np.save(args.output, prediction.future_positions)
    print(f"latency_ms={prediction.latency_ms:.2f} horizon={prediction.horizon_steps}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="lmp", description="Lung motion prediction (research only)")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-v", "--verbose", action="store_true")
    common.add_argument("--config", nargs="+", help="YAML files merged left to right")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("preprocess", parents=[common], help="validate VTK files and build the Zarr store")
    p.add_argument("--all-phases", action="store_true", help="include EndInhalation references")
    p.set_defaults(func=cmd_preprocess)

    p = sub.add_parser("train", parents=[common], help="train/evaluate models (use torchrun for multi-GPU)")
    p.add_argument("--sequence", nargs="+")
    p.add_argument("--fold", nargs="+", type=int)
    p.add_argument("--output")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--max-epochs", type=int)
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("export", parents=[common], help="export a trained fold to the artifact contract")
    p.add_argument("run_dir")
    p.add_argument("--sequence", required=True)
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--version", default="0.1.0")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser("predict", parents=[common], help="run the exported model on a (T, N, 3) .npy file")
    p.add_argument("artifact")
    p.add_argument("frames")
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output", default="prediction.npy")
    p.set_defaults(func=cmd_predict)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
