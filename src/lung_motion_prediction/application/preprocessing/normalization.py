"""Per-feature standardisation fitted on training data only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Standardizer:
    mean: NDArray[np.float64]
    scale: NDArray[np.float64]

    @classmethod
    def fit(cls, values: NDArray[np.floating], eps: float = 1e-12) -> Standardizer:
        v = np.asarray(values, dtype=np.float64)
        scale = v.std(axis=0)
        return cls(v.mean(axis=0), np.where(scale < eps, 1.0, scale))

    def transform(self, values: NDArray[np.floating]) -> NDArray[np.float64]:
        return (np.asarray(values, dtype=np.float64) - self.mean) / self.scale

    def inverse(self, values: NDArray[np.floating]) -> NDArray[np.float64]:
        return np.asarray(values, dtype=np.float64) * self.scale + self.mean
