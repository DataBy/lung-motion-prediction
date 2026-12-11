"""Thin entry point: raw VTK -> validated Zarr store + manifest. See `lmp preprocess --help`."""

import sys

from lung_motion_prediction.presentation.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["preprocess", *sys.argv[1:]]))
