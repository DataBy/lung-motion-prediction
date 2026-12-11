"""Temporal windowing that never crosses a segment boundary."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

Segment = tuple[int, int]  # half-open frame range [start, stop) inside ONE sequence


def window_starts(length: int, input_steps: int, prediction_steps: int, stride: int) -> NDArray[np.int64]:
    if min(input_steps, prediction_steps, stride) < 1:
        raise ValueError("input_steps, prediction_steps and stride must be >= 1")
    last = length - (input_steps + prediction_steps)
    return np.arange(0, last + 1, stride, dtype=np.int64) if last >= 0 else np.empty(0, dtype=np.int64)


def make_windows(
    series: NDArray[np.floating],
    segments: list[Segment],
    input_steps: int,
    prediction_steps: int,
    stride: int = 1,
) -> tuple[NDArray[np.floating], NDArray[np.floating], NDArray[np.int64]]:
    """Build ``X (W, input_steps, F)``, ``Y (W, prediction_steps, F)`` and the first frame of each
    window ``(W,)`` from ``series (T, F)``. Each segment is windowed independently, so a window
    never spans two segments (e.g. a train block and the test block next to it).
    """
    xs, ys, firsts = [], [], []
    for start, stop in segments:
        if not 0 <= start <= stop <= series.shape[0]:
            raise ValueError(f"segment {(start, stop)} outside the series of length {series.shape[0]}")
        for s in window_starts(stop - start, input_steps, prediction_steps, stride) + start:
            xs.append(series[s : s + input_steps])
            ys.append(series[s + input_steps : s + input_steps + prediction_steps])
            firsts.append(s)
    n_features = series.shape[1]
    if not xs:
        empty_x = np.empty((0, input_steps, n_features), dtype=series.dtype)
        empty_y = np.empty((0, prediction_steps, n_features), dtype=series.dtype)
        return empty_x, empty_y, np.empty(0, dtype=np.int64)
    return np.stack(xs), np.stack(ys), np.asarray(firsts, dtype=np.int64)


def frames_to_seconds(frames: int, time_step_s: float | None) -> float | None:
    """Convert a horizon in frames to seconds only when the time step is known."""
    return None if time_step_s is None else frames * time_step_s
