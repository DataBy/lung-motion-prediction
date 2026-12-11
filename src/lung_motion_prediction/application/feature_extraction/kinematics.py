"""Motion features. Time-derived quantities take explicit ``times``: pass seconds only when the
time step is verified, otherwise pass frame indices (the result is then per frame)."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating]


def displacement(positions: FloatArray, reference: FloatArray | None = None) -> NDArray[np.float64]:
    """Vertex displacement ``(T, N, 3)`` relative to ``reference`` (default: first frame)."""
    ref = positions[0] if reference is None else reference
    return positions.astype(np.float64) - ref.astype(np.float64)


def displacement_magnitude(disp: FloatArray) -> NDArray[np.float64]:
    return np.linalg.norm(disp.astype(np.float64), axis=-1)


def _check_times(positions: FloatArray, times: FloatArray) -> NDArray[np.float64]:
    t = np.asarray(times, dtype=np.float64)
    if t.shape != (positions.shape[0],):
        raise ValueError("times must have one entry per frame")
    if np.any(np.diff(t) <= 0):
        raise ValueError("times must be strictly increasing")
    return t


def velocity(positions: FloatArray, times: FloatArray) -> NDArray[np.float64]:
    """First derivative along time using the real (possibly non-uniform) spacing."""
    t = _check_times(positions, times)
    return np.gradient(positions.astype(np.float64), t, axis=0)


def acceleration(positions: FloatArray, times: FloatArray) -> NDArray[np.float64]:
    t = _check_times(positions, times)
    return np.gradient(velocity(positions, t), t, axis=0)


def temporal_variation(positions: FloatArray) -> NDArray[np.float64]:
    """Mean absolute frame-to-frame vertex step ``(T-1,)``."""
    step = np.linalg.norm(np.diff(positions.astype(np.float64), axis=0), axis=-1)
    return step.mean(axis=-1)


def regions_by_quantile(reference_points: FloatArray, axis: int, n_regions: int) -> NDArray[np.int64]:
    """Label vertices by quantile bins along one coordinate axis (the caller picks the axis)."""
    values = reference_points[:, axis]
    edges = np.quantile(values, np.linspace(0, 1, n_regions + 1)[1:-1])
    return np.searchsorted(edges, values).astype(np.int64)


def regional_displacement(disp: FloatArray, labels: NDArray[np.int64]) -> NDArray[np.float64]:
    """Mean displacement magnitude per region, ``(T, R)``."""
    mag = displacement_magnitude(disp)
    n_regions = int(labels.max()) + 1
    return np.stack([mag[:, labels == r].mean(axis=1) for r in range(n_regions)], axis=1)


def dominant_frequency_hz(signal: FloatArray, times_s: FloatArray, rtol: float = 1e-3) -> float:
    """Dominant non-zero frequency of a 1-D signal. Requires uniform, verified timestamps."""
    t = np.asarray(times_s, dtype=np.float64)
    dt = np.diff(t)
    if dt.size < 3 or not np.allclose(dt, dt[0], rtol=rtol):
        raise ValueError("signal must be uniformly sampled with at least 4 samples")
    x = np.asarray(signal, dtype=np.float64)
    x = x - x.mean()
    spectrum = np.abs(np.fft.rfft(x * np.hanning(x.size)))
    freqs = np.fft.rfftfreq(x.size, d=float(dt[0]))
    spectrum[0] = 0.0
    return float(freqs[int(np.argmax(spectrum))])
