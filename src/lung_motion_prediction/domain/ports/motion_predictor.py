"""Contract shared by baselines, trained models and the exported inference engine."""

from __future__ import annotations

from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from lung_motion_prediction.domain.entities import Prediction


class MotionPredictor(Protocol):
    def predict(self, frames: NDArray[np.floating], horizon: int) -> Prediction:
        """``frames`` is ``(T, N, 3)`` ordered oldest to newest."""
        ...
