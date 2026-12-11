"""Discover and read the 4DMRI moving-lung-mesh dataset layout.

Layout (observed, not assumed)::

    <root>/<ReferencePhase>/<MRIk>/MovingMRmesh/<Left|Right>/state_NNNN.vtk
    <root>/<ReferencePhase>/<MRIk>/MovingMRmesh/lungs_<left|right>_surface.vtk
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

import numpy as np

from lung_motion_prediction.config import DatasetConfig
from lung_motion_prediction.domain.entities import (
    FileRecord,
    MeshSequence,
    SequenceDescriptor,
    SequenceReadResult,
)
from lung_motion_prediction.infrastructure.datasets.vtk_reader import (
    MeshReadError,
    file_sha256,
    read_vtk_mesh,
)

logger = logging.getLogger(__name__)

_STATE_RE = re.compile(r"^state_(\d+)\.vtk$")
_PHASE_CODES = {"EndExhalation": "EE", "EndInhalation": "EI"}
_FRAME_RATE_RE = re.compile(r"frame\s?rate of\s+([0-9]+(?:\.[0-9]+)?)\s*Hz", re.IGNORECASE)


def natural_key(text: str) -> list[int | str]:
    """Natural sort key: ``state_2`` < ``state_10``."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", text)]


def make_sequence_id(subject: str, phase: str, side: str) -> str:
    return f"{subject}_{_PHASE_CODES.get(phase, phase)}_{side.lower()}"


class VtkDatasetSource:
    """``DatasetSource`` implementation for the on-disk VTK dataset."""

    def __init__(self, root: Path, config: DatasetConfig) -> None:
        self._root = root
        self._config = config

    def discover(self) -> list[SequenceDescriptor]:
        """Recursively find sequences; each ``(phase, subject, side)`` is independent."""
        groups: dict[tuple[str, str, str], list[Path]] = {}
        for path in self._root.rglob("state_*.vtk"):
            side_dir = path.parent
            mesh_dir = side_dir.parent
            if mesh_dir.name != "MovingMRmesh" or side_dir.name not in ("Left", "Right"):
                continue
            subject_dir = mesh_dir.parent
            phase = subject_dir.parent.name
            if not _STATE_RE.match(path.name):
                continue
            groups.setdefault((phase, subject_dir.name, side_dir.name), []).append(path)

        descriptors: list[SequenceDescriptor] = []
        for (phase, subject, side), paths in sorted(groups.items(), key=lambda kv: natural_key(str(kv[0]))):
            if phase not in self._config.reference_phases or side not in self._config.sides:
                continue
            if self._config.subjects is not None and subject not in self._config.subjects:
                continue
            paths.sort(key=lambda p: natural_key(p.name))
            indices = tuple(int(_STATE_RE.match(p.name).group(1)) for p in paths)  # type: ignore[union-attr]
            reference = paths[0].parent.parent / f"lungs_{side.lower()}_surface.vtk"
            descriptors.append(
                SequenceDescriptor(
                    sequence_id=make_sequence_id(subject, phase, side),
                    subject_id=subject,
                    frame_paths=tuple(paths),
                    frame_indices=indices,
                    reference_surface_path=reference if reference.exists() else None,
                    attrs={"reference_phase": phase, "side": side},
                )
            )
        logger.info("Discovered %d sequences under %s", len(descriptors), self._root)
        return descriptors

    def documented_frame_rate_hz(self) -> float | None:
        if self._config.frame_rate_hz is not None:
            return self._config.frame_rate_hz
        readme = self._root / "README.md"
        if not readme.exists():
            return None
        match = _FRAME_RATE_RE.search(readme.read_text(encoding="utf-8", errors="replace"))
        return float(match.group(1)) if match else None

    def read_sequence(self, descriptor: SequenceDescriptor) -> SequenceReadResult:
        """Read every frame, tolerating corrupt or topologically different files.

        Frames whose vertex count or connectivity differ from the first readable frame are
        excluded from the tensor and recorded as ``topology_mismatch``.
        """
        records: list[FileRecord] = []
        kept_positions: list[np.ndarray] = []
        kept_indices: list[int] = []
        faces_ref: np.ndarray | None = None
        n_ref: int | None = None
        dtype = np.dtype(self._config.storage_dtype)

        for path, index in zip(descriptor.frame_paths, descriptor.frame_indices, strict=True):
            size = path.stat().st_size if path.exists() else 0
            digest = file_sha256(path) if path.exists() else ""
            try:
                mesh = read_vtk_mesh(path)
            except (MeshReadError, OSError) as exc:
                records.append(
                    FileRecord(
                        descriptor.sequence_id, str(path), index, size, digest, "unreadable", error=str(exc)
                    )
                )
                continue
            if n_ref is None:
                n_ref, faces_ref = mesh.n_points, mesh.faces
            same = mesh.n_points == n_ref and (
                (mesh.faces is None and faces_ref is None)
                or (
                    mesh.faces is not None and faces_ref is not None and np.array_equal(mesh.faces, faces_ref)
                )
            )
            status = "ok" if same else "topology_mismatch"
            arrays = ",".join(
                sorted([f"point:{k}" for k in mesh.point_data] + [f"cell:{k}" for k in mesh.cell_data])
            )
            records.append(
                FileRecord(
                    descriptor.sequence_id,
                    str(path),
                    index,
                    size,
                    digest,
                    status,
                    mesh.n_points,
                    mesh.n_faces,
                    data_arrays=arrays,
                )
            )
            if same:
                kept_positions.append(mesh.points.astype(dtype, copy=False))
                kept_indices.append(index)

        if not kept_positions:
            return SequenceReadResult(None, tuple(records))

        n_surface = self._surface_point_count(descriptor, faces_ref, n_ref or 0)
        sequence = MeshSequence(
            sequence_id=descriptor.sequence_id,
            subject_id=descriptor.subject_id,
            positions=np.stack(kept_positions),
            faces=faces_ref,
            frame_indices=np.asarray(kept_indices, dtype=np.int64),
            n_surface_points=n_surface,
            time_step_s=None,
            spatial_units=self._config.spatial_units,
            coordinate_system=self._config.coordinate_system,
            attrs=dict(descriptor.attrs),
        )
        return SequenceReadResult(sequence, tuple(records))

    @staticmethod
    def _surface_point_count(descriptor: SequenceDescriptor, faces: np.ndarray | None, n_points: int) -> int:
        if descriptor.reference_surface_path is not None:
            try:
                n_surface = read_vtk_mesh(descriptor.reference_surface_path).n_points
                if n_surface <= n_points:
                    return n_surface
            except MeshReadError:
                logger.warning("Unreadable reference surface for %s", descriptor.sequence_id)
        if faces is not None:
            return int(faces.max()) + 1
        return n_points
