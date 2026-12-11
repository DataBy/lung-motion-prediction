"""Read legacy VTK polydata files into domain ``Mesh`` objects (PyVista/VTK backend)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pyvista as pv

from lung_motion_prediction.domain.entities import Mesh


class MeshReadError(Exception):
    """The file is missing, corrupt or not a supported triangle surface."""


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_vtk_mesh(path: Path) -> Mesh:
    """Read one VTK/VTP file. Raises ``MeshReadError`` for anything that is not a triangle mesh."""
    try:
        data = pv.read(str(path))
    except Exception as exc:  # VTK raises heterogeneous errors for corrupt files
        raise MeshReadError(f"{path}: {exc}") from exc
    if not isinstance(data, pv.PolyData):
        raise MeshReadError(f"{path}: expected polydata, got {type(data).__name__}")
    if data.n_points == 0:
        raise MeshReadError(f"{path}: no points")
    faces: np.ndarray | None = None
    if data.n_cells:
        if not data.is_all_triangles:
            raise MeshReadError(f"{path}: contains non-triangular cells")
        faces = np.asarray(data.faces, dtype=np.int64).reshape(-1, 4)[:, 1:].copy()
    return Mesh(
        points=np.asarray(data.points).copy(),
        faces=faces,
        point_data={k: np.asarray(v) for k, v in data.point_data.items()},
        cell_data={k: np.asarray(v) for k, v in data.cell_data.items()},
    )


def write_vtk_mesh(path: Path, points: np.ndarray, faces: np.ndarray | None) -> None:
    """Write a triangle surface as ``.vtk`` or ``.vtp`` (binary)."""
    if faces is None:
        poly = pv.PolyData(np.asarray(points, dtype=np.float32))
    else:
        cells = np.hstack([np.full((faces.shape[0], 1), 3, dtype=np.int64), faces]).ravel()
        poly = pv.PolyData(np.asarray(points, dtype=np.float32), cells)
    poly.save(str(path), binary=True)
