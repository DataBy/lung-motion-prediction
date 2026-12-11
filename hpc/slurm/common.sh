#!/usr/bin/env bash
# Sourced by every .sbatch file. Nothing here is cluster specific: set the LMP_* variables in the
# environment (or in a cluster profile you source before `sbatch`, exported with --export=ALL).
#
#   LMP_PROJECT_DIR   project root (default: the directory you ran `sbatch` from)
#   LMP_MODULES       space-separated `module load` names, e.g. "python cuda"   (optional)
#   LMP_VENV          path of an existing virtualenv to activate               (optional)
#   LMP_RAW_DATA_DIR / LMP_PROCESSED_DIR / LMP_ARTIFACT_DIR / LMP_EXPERIMENT_DIR  data locations
#   LMP_CONFIG        space-separated YAML files (default: default + training + hpc)
set -euo pipefail

export LMP_PROJECT_DIR="${LMP_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
cd "$LMP_PROJECT_DIR"

if [[ -n "${LMP_MODULES:-}" ]]; then
    # shellcheck disable=SC2086
    module load ${LMP_MODULES}
fi
if [[ -n "${LMP_VENV:-}" ]]; then
    # shellcheck disable=SC1091
    source "${LMP_VENV}/bin/activate"
    RUN=(python)
else
    RUN=(uv run --frozen python)
fi

LMP_CONFIG="${LMP_CONFIG:-configs/default.yaml configs/training.yaml configs/hpc.yaml}"
# shellcheck disable=SC2206
CONFIG_ARGS=(--config ${LMP_CONFIG})

# One CPU thread pool per process: avoid oversubscription when several ranks share a node.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${OMP_NUM_THREADS}"
export PYTHONUNBUFFERED=1

echo "[lmp] job=${SLURM_JOB_ID:-none} node=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?} gpus=${SLURM_GPUS_ON_NODE:-0}"
