"""Zarr-backed ``DatasetRepository``: one group per sequence, chunked along time."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import numpy as np
import zarr
from numpy.typing import NDArray

from lung_motion_prediction.domain.entities import MeshSequence


class ZarrDatasetRepository:
    def __init__(self, root: Path, chunk_frames: int = 256) -> None:
        self._root = root
        self._chunk_frames = chunk_frames

    def _open(self, mode: Literal["r", "a"]) -> Any:
        return zarr.open_group(str(self._root), mode=mode)

    def write_sequence(self, sequence: MeshSequence) -> None:
        group = self._open("a")
        if sequence.sequence_id in group:
            del group[sequence.sequence_id]
        node = group.create_group(sequence.sequence_id)
        t, n, _ = sequence.positions.shape
        positions = node.create_array(
            "positions",
            shape=sequence.positions.shape,
            chunks=(min(self._chunk_frames, t), n, 3),
            dtype=sequence.positions.dtype,
        )
        positions[:] = sequence.positions
        node.create_array("frame_indices", data=sequence.frame_indices)
        if sequence.faces is not None:
            node.create_array("faces", data=sequence.faces)
        info: dict[str, Any] = {
            "subject_id": sequence.subject_id,
            "n_surface_points": sequence.n_surface_points,
            "time_step_s": sequence.time_step_s,
            "spatial_units": sequence.spatial_units,
            "coordinate_system": sequence.coordinate_system,
            "attrs": sequence.attrs,
        }
        node.attrs.update(info)

    def sequence_ids(self) -> list[str]:
        if not self._root.exists():
            return []
        return sorted(name for name, _ in self._open("r").groups())

    def sequence_info(self, sequence_id: str) -> dict[str, Any]:
        node = self._open("r")[sequence_id]
        shape = tuple(int(s) for s in node["positions"].shape)
        return {**dict(node.attrs), "shape": shape, "dtype": str(node["positions"].dtype)}

    def read_frames(self, sequence_id: str, start: int, stop: int) -> NDArray[np.floating]:
        return np.asarray(self._open("r")[sequence_id]["positions"][start:stop])

    def read_frame_indices(self, sequence_id: str) -> NDArray[np.int64]:
        return np.asarray(self._open("r")[sequence_id]["frame_indices"][:])

    def read_faces(self, sequence_id: str) -> NDArray[np.int64] | None:
        node = self._open("r")[sequence_id]
        return np.asarray(node["faces"][:]) if "faces" in node else None

    def read_sequence(self, sequence_id: str) -> MeshSequence:
        info = self.sequence_info(sequence_id)
        n_frames = info["shape"][0]
        return MeshSequence(
            sequence_id=sequence_id,
            subject_id=info["subject_id"],
            positions=self.read_frames(sequence_id, 0, n_frames),
            faces=self.read_faces(sequence_id),
            frame_indices=self.read_frame_indices(sequence_id),
            n_surface_points=info["n_surface_points"],
            time_step_s=info["time_step_s"],
            spatial_units=info["spatial_units"],
            coordinate_system=info["coordinate_system"],
            attrs=info["attrs"],
        )
