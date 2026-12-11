from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from tests.fixtures.synthetic import write_vtk_dataset

from lung_motion_prediction.config import DatasetConfig
from lung_motion_prediction.infrastructure.datasets.dataset_scanner import (
    VtkDatasetSource,
    natural_key,
)
from lung_motion_prediction.infrastructure.datasets.vtk_reader import MeshReadError, read_vtk_mesh


def test_natural_sort_orders_numbers_numerically() -> None:
    names = ["state_10.vtk", "state_2.vtk", "state_1.vtk"]
    assert sorted(names, key=natural_key) == ["state_1.vtk", "state_2.vtk", "state_10.vtk"]


def test_discovery_finds_independent_sequences_and_subjects(tmp_path: Path) -> None:
    root = write_vtk_dataset(tmp_path / "raw", n_frames=12)
    descriptors = VtkDatasetSource(root, DatasetConfig()).discover()
    assert [d.sequence_id for d in descriptors] == ["MRI1_EE_left", "MRI2_EE_left"]
    assert {d.subject_id for d in descriptors} == {"MRI1", "MRI2"}
    assert descriptors[0].frame_indices == tuple(range(12))
    assert descriptors[0].reference_surface_path is not None


def test_read_sequence_roundtrips_points_faces_and_surface_count(tmp_path: Path) -> None:
    root = write_vtk_dataset(tmp_path / "raw", n_frames=6)
    source = VtkDatasetSource(root, DatasetConfig())
    result = source.read_sequence(source.discover()[0])
    seq = result.sequence
    assert seq is not None and all(r.status == "ok" for r in result.records)
    assert seq.positions.shape == (6, 42 + 5, 3) and seq.positions.dtype == np.float32
    assert seq.n_surface_points == 42 and seq.faces is not None and seq.faces.shape[1] == 3


def test_frame_rate_is_read_from_documentation_not_invented(tmp_path: Path) -> None:
    root = write_vtk_dataset(tmp_path / "raw", n_frames=3)
    assert VtkDatasetSource(root, DatasetConfig()).documented_frame_rate_hz() == 2.25
    (root / "README.md").write_text("no timing information here")
    assert VtkDatasetSource(root, DatasetConfig()).documented_frame_rate_hz() is None


def test_corrupt_and_mismatched_files_are_reported(tmp_path: Path) -> None:
    root = write_vtk_dataset(tmp_path / "raw", n_frames=6, subjects=("MRI1",))
    frames = root / "EndExhalation/MRI1/MovingMRmesh/Left"
    (frames / "state_0002.vtk").write_text("this is not a vtk file")
    source = VtkDatasetSource(root, DatasetConfig())
    result = source.read_sequence(source.discover()[0])
    statuses = {r.frame_index: r.status for r in result.records}
    assert statuses[2] == "unreadable"
    assert result.sequence is not None and 2 not in result.sequence.frame_indices.tolist()
    with pytest.raises(MeshReadError):
        read_vtk_mesh(frames / "state_0002.vtk")
    with pytest.raises(MeshReadError):
        read_vtk_mesh(frames / "does_not_exist.vtk")
