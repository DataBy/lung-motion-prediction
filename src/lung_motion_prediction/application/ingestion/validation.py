"""Sequence-level validation. Blocking problems (objective: unreadable, NaN/Inf, gaps, topology) are ``error``; observations are ``warning``/``info``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from lung_motion_prediction.application.feature_extraction import geometry
from lung_motion_prediction.domain.entities import FileRecord, MeshSequence

Severity = Literal["error", "warning", "info"]


@dataclass(frozen=True, slots=True)
class Issue:
    severity: Severity
    code: str
    message: str


@dataclass(slots=True)
class SequenceValidation:
    sequence_id: str
    issues: list[Issue] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool:
        return not any(i.severity == "error" for i in self.issues)

    def add(self, severity: Severity, code: str, message: str) -> None:
        self.issues.append(Issue(severity, code, message))


def validate_records(sequence_id: str, records: tuple[FileRecord, ...], result: SequenceValidation) -> None:
    """File-level checks: corrupt files and topology mismatches."""
    bad = [r for r in records if r.status == "unreadable"]
    mismatch = [r for r in records if r.status == "topology_mismatch"]
    if bad:
        result.add("error", "corrupt_files", f"{len(bad)} unreadable file(s), first: {bad[0].path}")
    if mismatch:
        result.add(
            "error",
            "topology_mismatch",
            f"{len(mismatch)} file(s) differ in vertex count or connectivity from the first frame",
        )
    arrays = sorted({r.data_arrays for r in records if r.data_arrays})
    result.metrics["data_arrays"] = arrays
    result.metrics["n_files"] = len(records)


def validate_sequence(sequence: MeshSequence, max_step_to_extent_ratio: float = 0.05) -> SequenceValidation:
    """Checks that can be decided from the tensor alone."""
    result = SequenceValidation(sequence.sequence_id)
    pos = sequence.positions
    idx = sequence.frame_indices

    # Finite values
    n_bad = int((~np.isfinite(pos)).sum())
    result.metrics["non_finite_values"] = n_bad
    if n_bad:
        result.add("error", "non_finite", f"{n_bad} NaN/Inf coordinate values")

    # Temporal ordering and completeness
    if np.any(np.diff(idx) <= 0):
        result.add("error", "temporal_order", "frame indices are not strictly increasing")
    expected = int(idx[-1] - idx[0] + 1)
    missing = expected - idx.size
    result.metrics.update(
        first_frame=int(idx[0]),
        last_frame=int(idx[-1]),
        n_frames=int(idx.size),
        missing_frames=int(max(missing, 0)),
    )
    if missing > 0:
        result.add("error", "missing_frames", f"{missing} frame(s) missing between {idx[0]} and {idx[-1]}")

    # Topology
    if sequence.faces is not None:
        faces = sequence.faces
        if faces.min() < 0 or faces.max() >= sequence.n_surface_points:
            result.add("error", "face_index_range", "faces reference vertices outside the surface block")
        degenerate = int(
            (faces[:, 0] == faces[:, 1]).sum()
            + (faces[:, 1] == faces[:, 2]).sum()
            + (faces[:, 0] == faces[:, 2]).sum()
        )
        if degenerate:
            result.add("error", "degenerate_faces", f"{degenerate} degenerate triangle edges")
        closed = geometry.is_closed_manifold(faces)
        result.metrics["closed_manifold"] = closed
        if not closed:
            result.add("warning", "open_surface", "surface is not a closed manifold: volumes are undefined")
    else:
        result.metrics["closed_manifold"] = False
        result.add("warning", "no_faces", "no cells: surface area and volume are unavailable")

    # Vertex correspondence: identical topology by construction + temporal continuity.
    if n_bad == 0 and pos.shape[0] > 1:
        step = np.linalg.norm(np.diff(pos.astype(np.float64), axis=0), axis=-1)  # (T-1, N)
        extent = float(np.linalg.norm(pos[0].max(axis=0) - pos[0].min(axis=0)))
        max_step = float(step.max())
        result.metrics.update(
            max_vertex_step=max_step,
            mean_vertex_step=float(step.mean()),
            reference_extent=extent,
            max_step_to_extent=max_step / extent,
        )
        if max_step > max_step_to_extent_ratio * extent:
            # Large steps are real breathing motion in this dataset (verified on all sequences),
            # so they are reported, not rejected: there is no objective threshold for "a jump".
            result.add(
                "warning",
                "large_vertex_step",
                f"max inter-frame vertex step {max_step:.3g} exceeds "
                f"{max_step_to_extent_ratio:.0%} of the mesh extent; inspect for registration errors",
            )
    result.add(
        "info",
        "correspondence_scope",
        "vertex identity is consistent within this sequence (same topology, no jumps); "
        "this does NOT establish anatomical correspondence across sequences or subjects",
    )
    return result


def verify_units_from_volume(
    sequence: MeshSequence, frame_index: int, documented_volume_ml: float, tolerance: float
) -> dict[str, Any]:
    """Compare the mesh volume at a documented reference frame with the documented value.

    Coordinates in millimetres give ``volume / 1000`` in millilitres; this is a consistency
    check against external documentation, not a proof for arbitrary data.
    """
    out: dict[str, Any] = {
        "sequence_id": sequence.sequence_id,
        "frame_index": frame_index,
        "documented_volume_ml": documented_volume_ml,
        "verified": False,
    }
    where = np.nonzero(sequence.frame_indices == frame_index)[0]
    if where.size == 0 or sequence.faces is None:
        out["reason"] = "reference frame or faces unavailable"
        return out
    volume = geometry.mesh_volume(sequence.positions[where[0], : sequence.n_surface_points], sequence.faces)
    if volume is None:
        out["reason"] = "surface not closed"
        return out
    ml = abs(float(volume)) / 1000.0
    ratio = ml / documented_volume_ml
    out.update(measured_volume_if_mm_ml=ml, ratio=ratio, verified=abs(ratio - 1.0) <= tolerance)
    return out


def check_cross_sequence_correspondence(
    vertex_counts: dict[str, int], subjects: dict[str, str], declared_verified: bool
) -> dict[str, Any]:
    """Decide whether sequences of different subjects may share a vertex-wise representation."""
    by_subject: dict[str, set[int]] = {}
    for seq_id, n in vertex_counts.items():
        by_subject.setdefault(subjects[seq_id], set()).add(n)
    all_counts = {n for counts in by_subject.values() for n in counts}
    same_count = len(all_counts) == 1
    return {
        "vertex_counts": vertex_counts,
        "identical_vertex_count_across_sequences": same_count,
        "declared_verified": declared_verified,
        "cross_subject_training_allowed": bool(declared_verified and same_count),
        "note": (
            "Equal vertex counts would not prove anatomical correspondence."
            if same_count
            else "Vertex counts differ between sequences: no vertex-wise correspondence exists; "
            "a geometric registration to a common reference is required before any "
            "cross-subject (displacement) training."
        ),
    }
