"""Contracts for reading raw sequences and for persisting processed ones."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from lung_motion_prediction.domain.entities import (
    MeshSequence,
    SequenceDescriptor,
    SequenceReadResult,
)


class DatasetSource(Protocol):
    """Discovers and reads raw sequences (for example VTK files on disk)."""

    def discover(self) -> list[SequenceDescriptor]: ...

    def read_sequence(self, descriptor: SequenceDescriptor) -> SequenceReadResult: ...

    def documented_frame_rate_hz(self) -> float | None:
        """Frame rate stated by the dataset documentation, if any."""
        ...


class DatasetRepository(Protocol):
    """Chunked storage for processed ``(T, N, 3)`` tensors."""

    def write_sequence(self, sequence: MeshSequence) -> None: ...

    def sequence_ids(self) -> list[str]: ...

    def sequence_info(self, sequence_id: str) -> dict[str, Any]: ...

    def read_frames(self, sequence_id: str, start: int, stop: int) -> NDArray[np.floating]: ...

    def read_faces(self, sequence_id: str) -> NDArray[np.int64] | None: ...
