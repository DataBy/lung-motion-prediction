"""Thin entry point for model export: `python scripts/export_model.py RUN_DIR --sequence ID`."""

import sys

from lung_motion_prediction.presentation.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["export", *sys.argv[1:]]))
