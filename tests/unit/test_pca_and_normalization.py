from __future__ import annotations

import numpy as np
import pytest
from tests.fixtures.synthetic import make_sequence

from lung_motion_prediction.application.preprocessing.normalization import Standardizer
from lung_motion_prediction.infrastructure.machine_learning.dimensionality_reduction.pca import (
    fit_pca,
    reconstruction_error,
)


def test_standardizer_roundtrip_and_zero_variance_safe() -> None:
    values = np.random.default_rng(0).normal(5, 3, (200, 4))
    values[:, 2] = 7.0
    std = Standardizer.fit(values)
    z = std.transform(values)
    assert np.allclose(z.mean(0), 0, atol=1e-9) and np.allclose(z.std(0)[[0, 1, 3]], 1)
    assert np.all(np.isfinite(z)) and np.allclose(std.inverse(z), values)


def test_pca_reconstruction_improves_with_components_and_is_near_exact_for_low_rank_motion() -> None:
    seq = make_sequence(120)
    errors = [reconstruction_error(fit_pca(seq.positions, k), seq.positions)["rmse"] for k in (1, 3, 8)]
    assert errors[0] >= errors[1] >= errors[2]
    assert errors[2] < 0.05  # synthetic motion is essentially low-rank plus 0.01 noise


def test_pca_basis_is_orthonormal_and_displacement_matches_difference_of_reconstructions() -> None:
    seq = make_sequence(80)
    basis = fit_pca(seq.positions, 5)
    gram = basis.components @ basis.components.T
    assert np.allclose(gram, np.eye(5), atol=1e-8)
    z = basis.project(seq.positions[:2])
    n = seq.n_vertices
    direct = basis.reconstruct(z[1:], n) - basis.reconstruct(z[:1], n)
    assert np.allclose(basis.reconstruct_displacement(z[1:] - z[:1], n), direct, atol=1e-9)
    assert basis.explained_variance_ratio.sum() <= 1.0 + 1e-9


def test_pca_fitted_on_training_frames_only() -> None:
    seq = make_sequence(100)
    train, held_out = seq.positions[:60], seq.positions[60:]
    basis = fit_pca(train, 4)
    assert np.allclose(basis.mean, train.reshape(60, -1).astype(np.float64).mean(0))
    assert not np.allclose(basis.mean, seq.positions.reshape(100, -1).astype(np.float64).mean(0))
    assert reconstruction_error(basis, held_out)["rmse"] < 1.0


def test_pca_components_are_clipped_to_available_data() -> None:
    seq = make_sequence(6)
    assert fit_pca(seq.positions, 50).n_components == 5
    with pytest.raises(ValueError, match="at least 2 frames"):
        fit_pca(seq.positions[:1], 2)
