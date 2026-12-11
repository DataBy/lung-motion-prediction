"""PCA of flattened vertex positions (scikit-learn backend) returning a framework-free basis."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA

from lung_motion_prediction.domain.entities import PcaBasis


def fit_pca(
    positions: NDArray[np.floating],
    n_components: int,
    svd_solver: str = "full",
    seed: int = 0,
) -> PcaBasis:
    """Fit on ``(T, N, 3)`` positions. Components are clipped to what the data can support."""
    if positions.shape[0] < 2:
        raise ValueError("PCA needs at least 2 frames")
    flat = positions.reshape(positions.shape[0], -1).astype(np.float64)
    k = min(n_components, flat.shape[0] - 1, flat.shape[1])
    pca = PCA(n_components=k, svd_solver=svd_solver, random_state=seed)
    pca.fit(flat)
    total = float(flat.var(axis=0, ddof=1).sum())
    return PcaBasis(
        mean=pca.mean_,
        components=pca.components_,
        explained_variance=pca.explained_variance_,
        total_variance=total,
    )


def reconstruction_error(basis: PcaBasis, positions: NDArray[np.floating]) -> dict[str, float]:
    """RMSE and maximum vertex error of project -> reconstruct, in coordinate units."""
    n = positions.shape[-2]
    recon = basis.reconstruct(basis.project(positions), n)
    err = np.linalg.norm(recon - positions.astype(np.float64), axis=-1)
    return {"rmse": float(np.sqrt((err**2).mean())), "mean": float(err.mean()), "max": float(err.max())}
