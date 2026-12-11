"""A single triangle surface mesh read from one file."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class Mesh:
    """Vertices (N, 3), optional triangle connectivity (F, 3) and attached arrays.

    ``faces`` is ``None`` when the source contains no cells. Non-triangular cells are
    rejected by the reader rather than silently converted.
    """

    points: NDArray[np.floating]
    faces: NDArray[np.int64] | None = None
    point_data: dict[str, NDArray[np.generic]] = field(default_factory=dict)
    cell_data: dict[str, NDArray[np.generic]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.points.ndim != 2 or self.points.shape[1] != 3:
            raise ValueError(f"points must have shape (N, 3), got {self.points.shape}")
        if self.faces is not None and (self.faces.ndim != 2 or self.faces.shape[1] != 3):
            raise ValueError(f"faces must have shape (F, 3), got {self.faces.shape}")

    @property
    def n_points(self) -> int:
        return int(self.points.shape[0])

    @property
    def n_faces(self) -> int:
        return 0 if self.faces is None else int(self.faces.shape[0])
