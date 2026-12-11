"""Summarise a finished run by model, subject, horizon step and fold."""

import argparse
import json
from pathlib import Path

from lung_motion_prediction.application.evaluation.report import summarize_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize_run(args.run_dir)["by_model"], indent=2))


if __name__ == "__main__":
    main()
