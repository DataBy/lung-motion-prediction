"""Vectorised mesh geometry. ``positions`` is ``(T, N, 3)`` or ``(N, 3)``; ``faces`` is ``(F, 3)``."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.floating]


def centroid(positions: FloatArray) -> NDArray[np.float64]:
    """Vertex centroid, ``(..., 3)``."""
    return positions.astype(np.float64).mean(axis=-2)


def bounding_box(positions: FloatArray) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Per-frame ``(min, max)`` corners, each ``(..., 3)``."""
    p = positions.astype(np.float64)
    return p.min(axis=-2), p.max(axis=-2)


def surface_area(positions: FloatArray, faces: NDArray[np.int64]) -> NDArray[np.float64]:
    tri = positions.astype(np.float64)[..., faces, :]
    cross = np.cross(tri[..., 1, :] - tri[..., 0, :], tri[..., 2, :] - tri[..., 0, :])
    return 0.5 * np.linalg.norm(cross, axis=-1).sum(axis=-1)


def is_closed_manifold(faces: NDArray[np.int64]) -> bool:
    """True when every undirected edge is shared by exactly two triangles."""
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return bool(np.all(counts == 2))


def mesh_volume(positions: FloatArray, faces: NDArray[np.int64]) -> NDArray[np.float64] | None:
    """Enclosed volume via the divergence theorem, in cubed coordinate units.

    Returns ``None`` unless the surface is a closed manifold (the volume is undefined otherwise).
    The sign follows the face orientation; callers should interpret negative values as inverted
    normals rather than a negative volume.
    """
    if not is_closed_manifold(faces):
        return None
    tri = positions.astype(np.float64)[..., faces, :]
    triple = np.einsum("...fi,...fi->...f", tri[..., 0, :], np.cross(tri[..., 1, :], tri[..., 2, :]))
    return triple.sum(axis=-1) / 6.0


def edge_lengths(positions: FloatArray, faces: NDArray[np.int64]) -> tuple[FloatArray, NDArray[np.int64]]:
    """Lengths ``(..., E)`` of the unique undirected edges and the edge list ``(E, 2)``."""
    edges = np.unique(
        np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), axis=1),
        axis=0,
    )
    p = positions.astype(np.float64)
    return np.linalg.norm(p[..., edges[:, 0], :] - p[..., edges[:, 1], :], axis=-1), edges


def geometric_deformation(
    positions: FloatArray, faces: NDArray[np.int64], reference_index: int = 0
) -> NDArray[np.float64]:
    """Relative edge-length change ``(T, E)`` with respect to ``positions[reference_index]``."""
    lengths, _ = edge_lengths(positions, faces)
    ref = lengths[reference_index]
    return (lengths - ref) / np.where(ref > 0, ref, np.nan)
