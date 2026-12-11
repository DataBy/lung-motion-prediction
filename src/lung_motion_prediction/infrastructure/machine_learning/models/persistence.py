"""Non-learned baselines that implement the ``MotionPredictor`` port."""

from __future__ import annotations

import time

import numpy as np
from numpy.typing import NDArray

from lung_motion_prediction.domain.entities import Prediction


class PersistenceModel:
    """Future position = last observed position (zero displacement)."""

    def __init__(self, time_step_s: float | None = None) -> None:
        self._dt = time_step_s

    def predict(self, frames: NDArray[np.floating], horizon: int) -> Prediction:
        t0 = time.perf_counter()
        last = frames[-1].astype(np.float64)
        disp = np.zeros((horizon, *last.shape))
        return Prediction(disp, last + disp, horizon, (time.perf_counter() - t0) * 1e3, self._dt)


class ConstantVelocityModel:
    """Future position = last position + velocity * k, velocity from the last two frames.

    Velocity is per frame, so ``k`` frames ahead needs no physical time step; the result is the
    same as using seconds because both factors scale identically on a uniform grid.
    """

    def __init__(self, time_step_s: float | None = None) -> None:
        self._dt = time_step_s

    def predict(self, frames: NDArray[np.floating], horizon: int) -> Prediction:
        if frames.shape[0] < 2:
            raise ValueError("constant velocity needs at least 2 frames")
        t0 = time.perf_counter()
        last = frames[-1].astype(np.float64)
        velocity = last - frames[-2].astype(np.float64)
        steps = np.arange(1, horizon + 1, dtype=np.float64)[:, None, None]
        disp = steps * velocity
        return Prediction(disp, last + disp, horizon, (time.perf_counter() - t0) * 1e3, self._dt)
