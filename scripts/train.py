"""Thin entry point for training. Multi-GPU: `torchrun --nproc_per_node=N scripts/train.py ...`."""

import sys

from lung_motion_prediction.presentation.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train", *sys.argv[1:]]))
