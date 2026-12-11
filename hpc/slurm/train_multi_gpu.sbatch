#!/usr/bin/env bash
# Single- or multi-node DDP through torchrun (one launcher per node, one rank per GPU).
#   Multi-GPU, one node:  sbatch --gpus-per-node=4 hpc/slurm/train_multi_gpu.sbatch
#   Multi-node:           sbatch --nodes=2 --gpus-per-node=4 hpc/slurm/train_multi_gpu.sbatch
# Add --partition/--account/--constraint etc. on the command line for your cluster.
# Set GPUS_PER_NODE to match --gpus-per-node when overriding it.
#SBATCH --job-name=lmp-train-ddp
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=2
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%x-%j.out
#SBATCH --error=logs/slurm/%x-%j.err
# Slurm runs a copy of this file, so locate the project through the submit directory.
source "${LMP_PROJECT_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}/hpc/slurm/common.sh"

GPUS_PER_NODE="${GPUS_PER_NODE:-${SLURM_GPUS_ON_NODE:-2}}"
MASTER_ADDR="$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)"
export MASTER_ADDR
export MASTER_PORT="${MASTER_PORT:-29500}"
# Keep CPU threads per rank bounded: the node's CPUs are shared by all local ranks.
export OMP_NUM_THREADS=$(( ${SLURM_CPUS_PER_TASK:-1} / GPUS_PER_NODE > 0 ? ${SLURM_CPUS_PER_TASK:-1} / GPUS_PER_NODE : 1 ))
OUT="${LMP_EXPERIMENT_DIR:-experiments}/${SLURM_JOB_NAME}-${SLURM_JOB_ID}"

# srun starts one torchrun per node; torchrun starts one rank per GPU on that node.
srun --ntasks="$SLURM_NNODES" --ntasks-per-node=1 "${RUN[@]}" -m torch.distributed.run \
    --nnodes="$SLURM_NNODES" --nproc_per_node="$GPUS_PER_NODE" \
    --rdzv_backend=c10d --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" --rdzv_id="$SLURM_JOB_ID" \
    scripts/train.py "${CONFIG_ARGS[@]}" --output "$OUT" "$@"
