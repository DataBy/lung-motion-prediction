"""Training losses."""

from __future__ import annotations

import numpy as np
import torch
from numpy.typing import NDArray


def physical_weights(scale: NDArray[np.floating]) -> torch.Tensor:
    """Per-component weights ``scale_k^2`` (normalised to mean 1).

    PCA components are orthonormal, so the squared error of *un-normalised* coefficients equals
    the squared error in vertex coordinates. Targets are standardised for optimisation, and these
    weights restore that equivalence: minimising the weighted loss minimises coordinate MSE.
    """
    w = torch.as_tensor(np.asarray(scale, dtype=np.float64) ** 2, dtype=torch.float32)
    return w / w.mean()


def weighted_mse(
    pred: torch.Tensor, target: torch.Tensor, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """Mean of ``weights * (pred - target)^2`` over batch, steps and components."""
    sq = (pred - target) ** 2
    return sq.mean() if weights is None else (sq * weights.to(sq.device)).mean()
