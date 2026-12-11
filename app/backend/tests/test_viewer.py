"""Viewer backend tests against the real exported artifact and the exported assets.

Run (from app/backend): LMP_ARTIFACT_DIR=... LMP_ASSETS_DIR=... pytest -q
Skipped automatically when the artifact or the assets are not available.
"""

from __future__ import annotations

import base64
import gzip
import os
from pathlib import Path

import numpy as np
import pytest

ARTIFACT = Path(os.environ.get("LMP_ARTIFACT_DIR", Path(__file__).resolve().parents[1] / "artifact"))
ASSETS = Path(os.environ.get("LMP_ASSETS_DIR", Path(__file__).resolve().parents[1] / "assets"))

pytestmark = pytest.mark.skipif(
    not (ARTIFACT / "manifest.json").exists() or not (ASSETS / "assets.json").exists(),
    reason="model artifact or viewer assets not available",
)


def dec(obj: dict) -> np.ndarray:
    return np.frombuffer(base64.b64decode(obj["data"]), dtype="<f4").reshape(obj["shape"])


@pytest.fixture(scope="module")
def service():
    from lung_viewer.service import ViewerService

    return ViewerService(ARTIFACT, ASSETS)


@pytest.fixture(scope="module")
def client(service):
    from fastapi.testclient import TestClient

    from lung_viewer import api

    api.get_service = lambda: service  # type: ignore[assignment]  # routes resolve it at call time
    return TestClient(api.app)


def test_numpy_network_matches_onnx(service):
    for frame in (15, 150, 299, 800, service.n_frames - 1):
        tr = service.trace_frame(frame)
        assert tr["parity_max_abs"] < 1e-5, frame


def test_batched_replay_matches_official_engine(service):
    assert service.replay_max_abs_mm < 1e-3


def test_replayed_test_metrics_reproduce_artifact_metrics(service):
    replay = service.meta()["test_summary"]
    stored = service.metrics["models"]
    assert replay["n_windows"] == stored["pca_lstm"]["n_windows"]
    for name in ("pca_lstm", "persistence", "constant_velocity"):
        np.testing.assert_allclose(replay[name], stored[name]["rmse"], rtol=2e-3, err_msg=name)


def test_trace_shapes(service):
    tr = service.trace_frame(200)
    assert dec(tr["z"]).shape == (16, 16)
    assert len(tr["layers"]) == 2
    for layer in tr["layers"]:
        for key in ("i", "f", "g", "o", "c", "h"):
            assert dec(layer[key]).shape == (16, 128)
    assert dec(tr["deltas_c"]).shape == (4, 16)
    assert tr["split"] == "test" and all(tr["truth"]["available"])
    # Gates are probabilities, the candidate is a tanh.
    g0 = tr["layers"][0]
    assert 0 <= dec(g0["f"]).min() and dec(g0["f"]).max() <= 1
    assert -1 <= dec(g0["g"]).min() and dec(g0["g"]).max() <= 1


def test_api_roundtrip(client, service):
    assert client.get("/api/health").json()["status"] == "ok"
    meta = client.get("/api/meta").json()
    assert meta["n_frames"] == service.n_frames and meta["n_components"] == 16
    r = client.get("/api/blob/left_positions", headers={"accept-encoding": "identity"})
    arr = np.frombuffer(r.content, dtype="<f4").reshape(meta["blobs"]["left_positions"]["shape"])
    np.testing.assert_array_equal(arr, service.left)
    r = client.get("/api/blob/pred_dc", headers={"accept-encoding": "gzip"})
    raw = r.content
    if raw[:2] == b"\x1f\x8b":  # some clients keep the encoding
        raw = gzip.decompress(raw)
    assert len(raw) == int(r.headers["X-Raw-Length"])
    assert client.get("/api/blob/nope").status_code == 404
    assert client.get("/api/trace/3").status_code == 422


def test_custom_prediction_equals_replay(client, service):
    frame = 640
    window = service.left[frame - 15 : frame + 1]
    body = {"frames": {"dtype": "f32", "shape": list(window.shape),
                       "data": base64.b64encode(window.astype("<f4").tobytes()).decode()}}
    out = client.post("/api/predict", json=body).json()
    np.testing.assert_allclose(dec(out["deltas_c"]), service.pred_dc[frame], atol=1e-3)
    bad = dict(body, frames=dict(body["frames"], shape=[16, 10, 3],
                                 data=base64.b64encode(np.zeros((16, 10, 3), "<f4").tobytes()).decode()))
    assert client.post("/api/predict", json=bad).status_code == 422
