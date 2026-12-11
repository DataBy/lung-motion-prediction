# syntax=docker/dockerfile:1.7
# Lung motion viewer: FastAPI + ONNX Runtime backend serving a Three.js UI.
# Build context = repository root (app/docker-compose.yml sets it); app/Dockerfile.dockerignore
# allow-lists exactly what enters the build (source, one model artifact, two 4D-MRI sequences).

# ---------------------------------------------------------------- 1. frontend (Vite + TypeScript)
FROM node:22-slim AS web
WORKDIR /web
COPY app/frontend/package.json app/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY app/frontend/ ./
RUN npm run build

# ---------------------------------------------------------------- 2. viewer assets from artifact + sequences
FROM python:3.12-slim AS assets
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
RUN pip install "numpy>=2.0,<3" "zarr>=3.0,<4" "onnx>=1.16"
WORKDIR /work
COPY src/lung_motion_prediction ./src/lung_motion_prediction
COPY app/tools/export_assets.py ./export_assets.py
COPY ["artifacts/exports/lung-motion-prediction/v0.1.0+MRI1_EE_left.f0", "./artifact"]
COPY data/processed/sequences.zarr ./sequences.zarr
RUN PYTHONPATH=/work/src python export_assets.py --artifact ./artifact --zarr ./sequences.zarr --out ./assets

# ---------------------------------------------------------------- 3. runtime
FROM python:3.12-slim AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/opt/lmp:/app \
    LMP_ARTIFACT_DIR=/app/artifact \
    LMP_ASSETS_DIR=/app/assets \
    LMP_STATIC_DIR=/app/static
COPY app/backend/requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt && rm /tmp/requirements.txt \
    && useradd --create-home --uid 10001 viewer
# The project's own inference engine (LungMotionPredictor) is used as-is, from source.
COPY src/lung_motion_prediction /opt/lmp/lung_motion_prediction
COPY app/backend/lung_viewer /app/lung_viewer
COPY ["artifacts/exports/lung-motion-prediction/v0.1.0+MRI1_EE_left.f0", "/app/artifact"]
COPY --from=assets /work/assets /app/assets
COPY --from=web /web/dist /app/static
USER viewer
WORKDIR /app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health', timeout=4).status == 200 else 1)"]
CMD ["uvicorn", "lung_viewer.api:app", "--host", "0.0.0.0", "--port", "8000"]
