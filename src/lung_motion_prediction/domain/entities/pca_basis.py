"""Linear PCA basis stored as plain arrays so inference needs no scikit-learn."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class PcaBasis:
    """``mean`` has shape ``(3N,)``; ``components`` has shape ``(K, 3N)`` with orthonormal rows."""

    mean: NDArray[np.floating]
    components: NDArray[np.floating]
    explained_variance: NDArray[np.floating]
    total_variance: float

    @property
    def n_components(self) -> int:
        return int(self.components.shape[0])

    @property
    def explained_variance_ratio(self) -> NDArray[np.float64]:
        return np.asarray(self.explained_variance, dtype=np.float64) / self.total_variance

    def project(self, positions: NDArray[np.floating]) -> NDArray[np.float64]:
        """``(..., N, 3)`` positions -> ``(..., K)`` coefficients."""
        flat = positions.reshape(*positions.shape[:-2], -1).astype(np.float64)
        return np.asarray((flat - self.mean) @ self.components.T.astype(np.float64), dtype=np.float64)

    def reconstruct(self, coefficients: NDArray[np.floating], n_vertices: int) -> NDArray[np.float64]:
        """``(..., K)`` coefficients -> ``(..., N, 3)`` positions."""
        flat = coefficients @ self.components.astype(np.float64) + self.mean
        return flat.reshape(*coefficients.shape[:-1], n_vertices, 3)

    def reconstruct_displacement(
        self, coefficient_delta: NDArray[np.floating], n_vertices: int
    ) -> NDArray[np.float64]:
        """Map coefficient *differences* to vertex displacements (the mean cancels out)."""
        flat = coefficient_delta @ self.components.astype(np.float64)
        return flat.reshape(*coefficient_delta.shape[:-1], n_vertices, 3)
