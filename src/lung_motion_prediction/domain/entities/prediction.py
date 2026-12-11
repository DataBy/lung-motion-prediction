"""Result of one forecasting call."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Prediction:
    """``displacements`` and ``future_positions`` have shape ``(H, N, 3)``.

    ``displacements[k]`` is relative to the last observed frame, so
    ``future_positions[k] == last_frame + displacements[k]``.
    """

    displacements: NDArray[np.floating]
    future_positions: NDArray[np.floating]
    horizon_steps: int
    latency_ms: float
    time_step_s: float | None = None

    def horizon_seconds(self) -> float | None:
        return None if self.time_step_s is None else self.horizon_steps * self.time_step_s
