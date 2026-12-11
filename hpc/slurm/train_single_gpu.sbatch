#!/usr/bin/env bash
# One GPU, one process.
#   sbatch --partition=<PARTITION> --account=<ACCOUNT> [--gres=gpu:1 | --gpus=1] hpc/slurm/train_single_gpu.sbatch
# Extra arguments are forwarded to `lmp train` (e.g. --sequence MRI1_EE_left --fold 0).
#SBATCH --job-name=lmp-train-1gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
# Slurm runs a copy of this file, so locate the project through the submit directory.
source "${LMP_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/hpc/slurm/common.sh"

nvidia-smi -L || echo "[lmp] nvidia-smi unavailable"
"${RUN[@]}" -m lung_motion_prediction.presentation.cli train "${CONFIG_ARGS[@]}" \
    --output "${LMP_EXPERIMENT_DIR:-experiments}/${SLURM_JOB_NAME}-${SLURM_JOB_ID}" "$@"
