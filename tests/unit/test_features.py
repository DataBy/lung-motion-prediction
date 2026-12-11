from __future__ import annotations

import numpy as np
import pytest

from lung_motion_prediction.application.feature_extraction import geometry, kinematics


def test_displacement_and_magnitude() -> None:
    pos = np.zeros((3, 2, 3))
    pos[1, :, 0], pos[2, :, 1] = 3.0, 4.0
    disp = kinematics.displacement(pos)
    assert np.allclose(kinematics.displacement_magnitude(disp), [[0, 0], [3, 3], [4, 4]])


def test_velocity_and_acceleration_use_real_time_spacing() -> None:
    t = np.array([0.0, 0.5, 1.5, 3.5])  # non-uniform
    pos = (2.0 * t**2)[:, None, None] * np.ones((1, 1, 3))
    vel = kinematics.velocity(pos, t)
    assert np.allclose(vel[1:-1, 0, 0], 4 * t[1:-1], atol=1.5)  # derivative of 2t^2 is 4t
    linear = (3.0 * t)[:, None, None] * np.ones((1, 1, 3))
    assert np.allclose(kinematics.velocity(linear, t), 3.0)
    assert np.allclose(kinematics.acceleration(linear, t), 0.0, atol=1e-9)
    with pytest.raises(ValueError):
        kinematics.velocity(linear, t[::-1])


def test_dominant_frequency_recovers_known_sine_and_rejects_irregular_sampling() -> None:
    t = np.arange(0, 60, 1 / 2.25)
    assert kinematics.dominant_frequency_hz(np.sin(2 * np.pi * 0.25 * t), t) == pytest.approx(0.25, abs=0.02)
    irregular = np.cumsum(np.random.default_rng(0).uniform(0.2, 0.8, 100))
    with pytest.raises(ValueError):
        kinematics.dominant_frequency_hz(np.sin(irregular), irregular)


def test_geometry_helpers() -> None:
    pts = np.array([[0.0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]])
    assert np.allclose(geometry.centroid(pts), [0.5, 0.5, 0.5])
    lo, hi = geometry.bounding_box(pts)
    assert np.allclose(lo, 0) and np.allclose(hi, 2)
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    assert geometry.is_closed_manifold(faces)
    assert abs(float(geometry.mesh_volume(pts, faces)) - 8 / 6) < 1e-9  # type: ignore[arg-type]


def test_deformation_regions_and_variation() -> None:
    faces = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    base = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
    seq = np.stack([base, base * 2.0])
    strain = geometry.geometric_deformation(seq, faces)
    assert np.allclose(strain[0], 0) and np.allclose(strain[1], 1.0)
    labels = kinematics.regions_by_quantile(base, axis=0, n_regions=2)
    assert set(labels.tolist()) == {0, 1}
    disp = kinematics.displacement(seq)
    assert kinematics.regional_displacement(disp, labels).shape == (2, 2)
    assert kinematics.temporal_variation(seq).shape == (1,)
