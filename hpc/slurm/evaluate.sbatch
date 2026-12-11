#!/usr/bin/env bash
# Summarise a finished run (per model / subject / horizon / fold). Usage:
#   sbatch hpc/slurm/evaluate.sbatch experiments/<run_dir>
#SBATCH --job-name=lmp-evaluate
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
# Slurm runs a copy of this file, so locate the project through the submit directory.
source "${LMP_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/hpc/slurm/common.sh"

"${RUN[@]}" scripts/evaluate.py "${1:?usage: evaluate.sbatch RUN_DIR}"
