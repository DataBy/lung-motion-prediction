#!/usr/bin/env bash
# Benchmark the stages on the allocated hardware (results in benchmarks/bench_*/).
# For inter-process communication timing use the multi-GPU launcher with `--stages comm`.
#SBATCH --job-name=lmp-benchmark
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
# Slurm runs a copy of this file, so locate the project through the submit directory.
source "${LMP_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/hpc/slurm/common.sh"

"${RUN[@]}" scripts/benchmark.py --config ${LMP_CONFIG} --workers 1 2 4 8 16 "$@"
