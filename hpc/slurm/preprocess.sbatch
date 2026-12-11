#!/usr/bin/env bash
# CPU job: validate the VTK dataset and build the Zarr store + manifest.
# Adapt on the command line, e.g.:
#   sbatch --partition=<PARTITION> --account=<ACCOUNT> --time=01:00:00 hpc/slurm/preprocess.sbatch
#SBATCH --job-name=lmp-preprocess
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
# Slurm runs a copy of this file, so locate the project through the submit directory.
source "${LMP_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/hpc/slurm/common.sh"

"${RUN[@]}" -m lung_motion_prediction.presentation.cli preprocess "${CONFIG_ARGS[@]}" "$@"
