from __future__ import annotations

import dataclasses

import numpy as np
from tests.fixtures.synthetic import icosphere, make_sequence

from lung_motion_prediction.application.feature_extraction import geometry
from lung_motion_prediction.application.ingestion.validation import (
    check_cross_sequence_correspondence,
    validate_sequence,
    verify_units_from_volume,
)
from lung_motion_prediction.domain.entities import MeshSequence


def codes(result) -> set[str]:  # type: ignore[no-untyped-def]
    return {i.code for i in result.issues if i.severity == "error"}


def test_clean_sequence_passes(sequence: MeshSequence) -> None:
    result = validate_sequence(sequence)
    assert result.passed and result.metrics["closed_manifold"] is True


def test_nan_and_inf_are_errors(sequence: MeshSequence) -> None:
    bad = sequence.positions.copy()
    bad[3, 4, 1] = np.nan
    bad[5, 2, 0] = np.inf
    result = validate_sequence(dataclasses.replace(sequence, positions=bad))
    assert "non_finite" in codes(result) and result.metrics["non_finite_values"] == 2


def test_missing_frames_and_order_are_detected(sequence: MeshSequence) -> None:
    idx = sequence.frame_indices.copy()
    keep = np.delete(np.arange(idx.size), [10, 11])
    gap = dataclasses.replace(sequence, positions=sequence.positions[keep], frame_indices=idx[keep])
    assert "missing_frames" in codes(validate_sequence(gap))
    shuffled = dataclasses.replace(sequence, frame_indices=idx[::-1].copy())
    assert "temporal_order" in codes(validate_sequence(shuffled))


def test_topology_checks(sequence: MeshSequence) -> None:
    assert sequence.faces is not None
    out_of_range = sequence.faces.copy()
    out_of_range[0, 0] = sequence.n_surface_points + 1
    assert "face_index_range" in codes(validate_sequence(dataclasses.replace(sequence, faces=out_of_range)))
    open_surface = sequence.faces[:-1]
    result = validate_sequence(dataclasses.replace(sequence, faces=open_surface))
    assert result.metrics["closed_manifold"] is False
    assert any(i.code == "open_surface" for i in result.issues)


def test_volume_matches_analytic_sphere_and_is_undefined_for_open_meshes() -> None:
    verts, faces = icosphere(3)
    volume = geometry.mesh_volume(verts * 10.0, faces)
    assert volume is not None
    assert abs(float(volume) - 4 / 3 * np.pi * 1000) / (4 / 3 * np.pi * 1000) < 0.02
    assert geometry.mesh_volume(verts, faces[:-1]) is None
    area = geometry.surface_area(verts * 10.0, faces)
    assert abs(float(area) - 4 * np.pi * 100) / (4 * np.pi * 100) < 0.02


def test_units_verification_uses_documented_volume() -> None:
    verts, faces = icosphere(3)
    seq = MeshSequence(
        "s", "MRI1", (verts * 10.0)[None].astype(np.float32), faces, np.array([0]), verts.shape[0]
    )
    true_ml = 4 / 3 * np.pi * 1000 / 1000
    assert verify_units_from_volume(seq, 0, true_ml, 0.05)["verified"] is True
    assert verify_units_from_volume(seq, 0, true_ml * 1000, 0.05)["verified"] is False
    assert verify_units_from_volume(seq, 99, true_ml, 0.05)["verified"] is False


def test_equal_vertex_counts_do_not_prove_cross_subject_correspondence() -> None:
    subjects = {"a": "MRI1", "b": "MRI2"}
    same = check_cross_sequence_correspondence({"a": 100, "b": 100}, subjects, declared_verified=False)
    assert same["identical_vertex_count_across_sequences"] and not same["cross_subject_training_allowed"]
    differ = check_cross_sequence_correspondence({"a": 100, "b": 120}, subjects, declared_verified=True)
    assert not differ["cross_subject_training_allowed"]
    declared = check_cross_sequence_correspondence({"a": 100, "b": 100}, subjects, declared_verified=True)
    assert declared["cross_subject_training_allowed"]


def test_large_steps_are_warnings_not_errors() -> None:
    seq = make_sequence(30)
    pos = seq.positions.copy()
    pos[15:] += 80.0
    result = validate_sequence(dataclasses.replace(seq, positions=pos), max_step_to_extent_ratio=0.05)
    assert result.passed and any(i.code == "large_vertex_step" for i in result.issues)
