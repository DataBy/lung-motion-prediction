"""Small synthetic breathing meshes: a subdivided icosahedron plus interior points."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from lung_motion_prediction.domain.entities import MeshSequence
from lung_motion_prediction.infrastructure.datasets.vtk_reader import write_vtk_mesh


def icosphere(subdivisions: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Closed, consistently oriented triangle mesh (outward normals)."""
    t = (1 + 5**0.5) / 2
    v = np.array(
        [
            (-1, t, 0),
            (1, t, 0),
            (-1, -t, 0),
            (1, -t, 0),
            (0, -1, t),
            (0, 1, t),
            (0, -1, -t),
            (0, 1, -t),
            (t, 0, -1),
            (t, 0, 1),
            (-t, 0, -1),
            (-t, 0, 1),
        ],
        dtype=float,
    )
    f = np.array(
        [
            (0, 11, 5),
            (0, 5, 1),
            (0, 1, 7),
            (0, 7, 10),
            (0, 10, 11),
            (1, 5, 9),
            (5, 11, 4),
            (11, 10, 2),
            (10, 7, 6),
            (7, 1, 8),
            (3, 9, 4),
            (3, 4, 2),
            (3, 2, 6),
            (3, 6, 8),
            (3, 8, 9),
            (4, 9, 5),
            (2, 4, 11),
            (6, 2, 10),
            (8, 6, 7),
            (9, 8, 1),
        ]
    )
    verts = [tuple(p / np.linalg.norm(p)) for p in v]
    for _ in range(subdivisions):
        cache: dict[tuple[int, int], int] = {}
        new_faces = []

        def midpoint(a: int, b: int, cache: dict[tuple[int, int], int] = cache) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                m = (np.array(verts[a]) + np.array(verts[b])) / 2
                verts.append(tuple(m / np.linalg.norm(m)))
                cache[key] = len(verts) - 1
            return cache[key]

        for a, b, c in f:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        f = np.array(new_faces)
    return np.array(verts), f.astype(np.int64)


def make_sequence(
    n_frames: int = 160,
    seed: int = 0,
    sequence_id: str = "MRI1_EE_left",
    period_frames: float = 20.0,
    n_interior: int = 8,
    time_step_s: float | None = 1 / 2.25,
    spatial_units: str | None = "mm",
) -> MeshSequence:
    rng = np.random.default_rng(seed)
    surface, faces = icosphere(1)
    interior = rng.uniform(-0.5, 0.5, size=(n_interior, 3))
    base = np.vstack([surface, interior]) * 50.0
    phase = np.sin(2 * np.pi * np.arange(n_frames) / period_frames)
    scale = np.stack([1 + 0.05 * phase, 1 + 0.08 * phase, 1 + 0.15 * phase], axis=1)  # (T, 3)
    positions = base[None] * scale[:, None, :] + np.array([100.0, 50.0, -80.0])
    positions = positions + 0.01 * rng.standard_normal(positions.shape)
    return MeshSequence(
        sequence_id=sequence_id,
        subject_id=sequence_id.split("_")[0],
        positions=positions.astype(np.float32),
        faces=faces,
        frame_indices=np.arange(n_frames, dtype=np.int64),
        n_surface_points=surface.shape[0],
        time_step_s=time_step_s,
        spatial_units=spatial_units,
        attrs={
            "reference_phase": "EndExhalation",
            "side": "Left",
            "spatial_units_status": "declared_by_config" if spatial_units else "unverified",
            "time_step_source": "synthetic",
        },
    )


def write_vtk_dataset(root: Path, n_frames: int = 40, subjects: tuple[str, ...] = ("MRI1", "MRI2")) -> Path:
    """Create the on-disk layout of the real dataset with synthetic content."""
    root.mkdir(parents=True, exist_ok=True)
    (root / "README.md").write_text("Each 4DMRI was acquired with a **framerate of 2.25 Hz**.\n")
    for k, subject in enumerate(subjects):
        seq = make_sequence(n_frames, seed=k, sequence_id=f"{subject}_EE_left", n_interior=5 + 3 * k)
        mesh_dir = root / "EndExhalation" / subject / "MovingMRmesh"
        (mesh_dir / "Left").mkdir(parents=True)
        write_vtk_mesh(
            mesh_dir / "lungs_left_surface.vtk", seq.positions[0, : seq.n_surface_points], seq.faces
        )
        for i in range(n_frames):
            write_vtk_mesh(mesh_dir / "Left" / f"state_{i:04d}.vtk", seq.positions[i], seq.faces)
    return root
