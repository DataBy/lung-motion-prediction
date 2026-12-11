# lung-motion-prediction

Research-only forecasting of 3D lung mesh motion (PCA + LSTM/GRU) from 4DMRI-derived surface meshes.
Not clinically validated; not for instrument control.

## Quick start
```bash
uv sync --extra data --extra ml --extra hpc --extra viz --extra notebooks --group dev
uv run lmp preprocess --all-phases        # validate VTK files -> data/processed + data/metadata
uv run jupyter lab                        # open notebooks/05_model_training_hpc.ipynb
```

## Training: one notebook
`notebooks/05_model_training_hpc.ipynb` contains the whole training workflow: environment, hardware detection,
data loading, splits, PCA, data loaders, model config, training (CPU / 1 GPU in the kernel, or DDP via `torchrun`),
evaluation, headless plots, ONNX export (with PyTorch parity check) and a reproducibility record.
It trains only inside a Slurm allocation (or with `LMP_ALLOW_LOCAL_TRAINING=1`). Non-interactive equivalents:
`hpc/slurm/*.sbatch` (set partition/account on the `sbatch` command line).

## Dataset facts (measured)
20 sequences (5 subjects x 2 reference phases x 2 sides), 1500 frames each = 30,000 files; triangle surfaces plus
interior grid points; no point/cell data; frame rate 2.25 Hz (documented in the dataset README); coordinates are mm
(volumes match README Table 1). Vertex counts differ between sequences, so there is **no cross-subject
correspondence**: leave-one-subject-out is blocked and each sequence is evaluated with blocked temporal folds.

## Other entry points
`uv run lmp export RUN_DIR --sequence ID` · `uv run lmp predict ARTIFACT frames.npy` ·
`uv run python scripts/benchmark.py` · `uv run pytest` · `uv run ruff check . && uv run mypy`

## Web viewer
`app/` is a dockerized viewer for an exported artifact: a Three.js animation of both lungs, a slice whose
coordinates follow the breathing motion, the model's forecast against what was recorded, and a step-by-step view
of the math. `docker compose -f app/docker-compose.yml up --build`, then open http://localhost:8000
(details in `app/README.md`).
