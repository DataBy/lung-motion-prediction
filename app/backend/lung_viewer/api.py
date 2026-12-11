"""HTTP API + static UI. Research and simulation use only."""

from __future__ import annotations

import base64
import logging
import os
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from lung_motion_prediction.application.inference.predictor import InvalidInputError
from lung_viewer.service import ViewerService

logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = Path(os.environ.get("LMP_ARTIFACT_DIR", ROOT / "artifact"))
ASSETS_DIR = Path(os.environ.get("LMP_ASSETS_DIR", ROOT / "assets"))
STATIC_DIR = Path(os.environ.get("LMP_STATIC_DIR", ROOT / "static"))
MAX_CUSTOM_FRAMES = 64


@lru_cache(maxsize=1)
def get_service() -> ViewerService:
    return ViewerService(ARTIFACT_DIR, ASSETS_DIR)


@asynccontextmanager
async def lifespan(_: FastAPI):  # type: ignore[no-untyped-def]
    get_service()  # load and precompute before accepting traffic
    yield


app = FastAPI(title="Lung motion viewer", version="1.0.0", lifespan=lifespan)


class EncodedArray(BaseModel):
    dtype: str = Field(pattern="^f32$")
    shape: list[int]
    data: str


class PredictRequest(BaseModel):
    frames: EncodedArray


@app.get("/api/health")
def health() -> dict[str, Any]:
    s = get_service()
    return {"status": "ok", "model": s.contract.model_name, "version": s.contract.model_version,
            "providers": s.predictor.providers}


@app.get("/api/meta")
def meta() -> JSONResponse:
    return JSONResponse(get_service().meta())


@app.get("/api/blob/{name}")
def blob(name: str, request: Request) -> Response:
    b = get_service().blob(name)
    if b is None:
        raise HTTPException(404, f"unknown blob {name!r}")
    headers = {
        "X-Raw-Length": str(b.raw_nbytes),
        "X-Dtype": b.dtype,
        "X-Shape": ",".join(map(str, b.shape)),
        "Cache-Control": "no-cache",
        "Access-Control-Expose-Headers": "X-Raw-Length, X-Dtype, X-Shape",
    }
    if "gzip" in request.headers.get("accept-encoding", ""):
        headers["Content-Encoding"] = "gzip"
        return Response(b.gz, media_type="application/octet-stream", headers=headers)
    import gzip

    return Response(gzip.decompress(b.gz), media_type="application/octet-stream", headers=headers)


@app.get("/api/trace/{frame}")
def trace(frame: int) -> JSONResponse:
    s = get_service()
    try:
        return JSONResponse(s.trace_frame(frame))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/predict")
def predict(req: PredictRequest) -> JSONResponse:
    """Forecast from caller-supplied frames (T, N, 3), e.g. a synthetic breathing window."""
    s = get_service()
    shape = req.frames.shape
    if len(shape) != 3 or not 1 <= shape[0] <= MAX_CUSTOM_FRAMES:
        raise HTTPException(422, f"frames must be (T<= {MAX_CUSTOM_FRAMES}, N, 3)")
    raw = base64.b64decode(req.frames.data, validate=True)
    if len(raw) != int(np.prod(shape)) * 4:
        raise HTTPException(422, "data length does not match shape")
    frames = np.frombuffer(raw, dtype="<f4").reshape(shape)
    try:
        return JSONResponse(s.trace_custom(frames))
    except InvalidInputError as exc:
        raise HTTPException(422, str(exc)) from exc


if STATIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="ui")
