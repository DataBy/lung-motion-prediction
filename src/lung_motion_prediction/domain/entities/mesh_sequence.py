"""A temporally ordered sequence of meshes that share one topology."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class SequenceDescriptor:
    """Where a sequence lives on disk, before any file is read."""

    sequence_id: str
    subject_id: str
    frame_paths: tuple[Path, ...]
    frame_indices: tuple[int, ...]
    reference_surface_path: Path | None = None
    attrs: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class MeshSequence:
    """Positions with shape ``(T, N, 3)``; the first ``n_surface_points`` vertices are
    the surface that ``faces`` indexes, the remaining ones are interior points.

    ``time_step_s``, ``spatial_units`` and ``coordinate_system`` are ``None`` unless they
    were verified or documented; consumers must not assume defaults.
    """

    sequence_id: str
    subject_id: str
    positions: NDArray[np.floating]
    faces: NDArray[np.int64] | None
    frame_indices: NDArray[np.int64]
    n_surface_points: int
    time_step_s: float | None = None
    spatial_units: str | None = None
    coordinate_system: str | None = None
    attrs: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.positions.ndim != 3 or self.positions.shape[2] != 3:
            raise ValueError(f"positions must have shape (T, N, 3), got {self.positions.shape}")
        if self.frame_indices.shape != (self.positions.shape[0],):
            raise ValueError("frame_indices must have one entry per frame")
        if not 0 < self.n_surface_points <= self.positions.shape[1]:
            raise ValueError("n_surface_points must be in (0, N]")

    @property
    def n_frames(self) -> int:
        return int(self.positions.shape[0])

    @property
    def n_vertices(self) -> int:
        return int(self.positions.shape[1])

    def timestamps_s(self) -> NDArray[np.float64] | None:
        """Seconds since the first frame, or ``None`` when the time step is unknown."""
        if self.time_step_s is None:
            return None
        return (self.frame_indices - self.frame_indices[0]).astype(np.float64) * self.time_step_s


@dataclass(frozen=True, slots=True)
class FileRecord:
    """Per-file outcome of a read, used to build the dataset manifest."""

    sequence_id: str
    path: str
    frame_index: int
    size_bytes: int
    sha256: str
    status: str  # "ok" | "unreadable" | "topology_mismatch"
    n_points: int | None = None
    n_faces: int | None = None
    error: str | None = None
    data_arrays: str = ""  # e.g. "point:scalars,cell:labels"; empty when the file has none


@dataclass(frozen=True, slots=True)
class SequenceReadResult:
    """``sequence`` is ``None`` when no frame could be read."""

    sequence: MeshSequence | None
    records: tuple[FileRecord, ...]
