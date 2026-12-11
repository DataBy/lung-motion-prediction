"""Use case: discover -> read -> validate -> store sequences and write the dataset manifest."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
import polars as pl

from lung_motion_prediction.application.ingestion.validation import (
    SequenceValidation,
    check_cross_sequence_correspondence,
    validate_records,
    validate_sequence,
    verify_units_from_volume,
)
from lung_motion_prediction.config import DatasetConfig, ProjectConfig
from lung_motion_prediction.domain.entities import (
    FileRecord,
    MeshSequence,
    SequenceDescriptor,
    SequenceReadResult,
)
from lung_motion_prediction.domain.ports import DatasetRepository, DatasetSource

logger = logging.getLogger(__name__)
T = TypeVar("T")
R = TypeVar("R")
MapFn = Callable[[Callable[[T], R], Sequence[T]], list[R]]


def dataset_fingerprint(records: list[FileRecord]) -> str:
    """Hash of every file's relative name and content hash; identifies the exact dataset."""
    digest = hashlib.sha256()
    for r in sorted(records, key=lambda r: r.path):
        digest.update(f"{Path(r.path).parts[-5:]}|{r.sha256}\n".encode())
    return digest.hexdigest()


def _units_check(sequence: MeshSequence, config: DatasetConfig) -> dict[str, Any] | None:
    subject = config.documented_references.get(sequence.subject_id)
    phase = sequence.attrs.get("reference_phase")
    side = sequence.attrs.get("side")
    if not subject or phase not in subject or side is None:
        return None
    ref = subject[phase]
    volume = ref.left_volume_ml if side == "Left" else ref.right_volume_ml
    return verify_units_from_volume(sequence, ref.state, volume, config.units_tolerance)


def build_dataset(
    source: DatasetSource,
    repository: DatasetRepository,
    config: ProjectConfig,
    metadata_dir: Path,
    map_fn: MapFn[SequenceDescriptor, SequenceReadResult] | None = None,
) -> dict[str, Any]:
    """Process every discovered sequence and write ``manifest.parquet`` + ``dataset_summary.json``.

    Sequences with blocking validation errors are reported but NOT written to the repository.
    """
    started = time.perf_counter()
    descriptors = source.discover()
    if not descriptors:
        raise FileNotFoundError("no sequences discovered; check paths.raw_dir")
    mapper = map_fn or (lambda f, items: [f(i) for i in items])
    results = mapper(source.read_sequence, descriptors)

    frame_rate = source.documented_frame_rate_hz()
    all_records: list[FileRecord] = []
    validations: list[SequenceValidation] = []
    units_reports: list[dict[str, Any]] = []
    sequences_info: list[dict[str, Any]] = []
    vertex_counts: dict[str, int] = {}
    subjects: dict[str, str] = {}

    for descriptor, result in zip(descriptors, results, strict=True):
        all_records.extend(result.records)
        validation = SequenceValidation(descriptor.sequence_id)
        validate_records(descriptor.sequence_id, result.records, validation)
        validations.append(validation)
        if result.sequence is None:
            validation.add("error", "no_readable_frames", "no frame could be read")
            continue
        seq = result.sequence
        tensor_checks = validate_sequence(seq, config.dataset.max_step_to_extent_ratio)
        validation.issues.extend(tensor_checks.issues)
        validation.metrics.update(tensor_checks.metrics)
        check = _units_check(seq, config.dataset)
        if check is not None:
            units_reports.append(check)

        units, units_status = seq.spatial_units, "declared_by_config" if seq.spatial_units else "unverified"
        if units is None and check is not None and check["verified"]:
            units, units_status = "mm", "verified_by_documented_volumes"
        seq = dataclasses.replace(
            seq,
            time_step_s=(1.0 / frame_rate) if frame_rate else None,
            spatial_units=units,
            attrs={
                **seq.attrs,
                "spatial_units_status": units_status,
                "time_step_source": "dataset README (documented, not embedded in files)"
                if frame_rate
                else "unavailable",
            },
        )
        vertex_counts[seq.sequence_id] = seq.n_vertices
        subjects[seq.sequence_id] = seq.subject_id
        info = {
            "sequence_id": seq.sequence_id,
            "subject_id": seq.subject_id,
            "n_frames": seq.n_frames,
            "n_vertices": seq.n_vertices,
            "n_surface_points": seq.n_surface_points,
            "n_faces": 0 if seq.faces is None else int(seq.faces.shape[0]),
            "spatial_units": units,
            "spatial_units_status": units_status,
            "time_step_s": seq.time_step_s,
            "passed_validation": validation.passed,
            "extent_mm_mean": float(np.ptp(seq.positions, axis=1).mean()),
            **{
                k: v
                for k, v in validation.metrics.items()
                if k in ("max_vertex_step", "mean_vertex_step", "closed_manifold", "missing_frames")
            },
        }
        sequences_info.append(info)
        if validation.passed:
            repository.write_sequence(seq)
        else:
            logger.error("Sequence %s failed validation; not stored", seq.sequence_id)

    cross = (
        check_cross_sequence_correspondence(
            vertex_counts, subjects, config.split.cross_subject_correspondence_verified
        )
        if vertex_counts
        else {}
    )
    summary: dict[str, Any] = {
        "n_sequences_discovered": len(descriptors),
        "n_sequences_stored": sum(v.passed for v in validations),
        "n_files": len(all_records),
        "n_files_ok": sum(r.status == "ok" for r in all_records),
        "subjects": sorted({d.subject_id for d in descriptors}),
        "fingerprint": dataset_fingerprint(all_records),
        "documented_frame_rate_hz": frame_rate,
        "time_step_s": (1.0 / frame_rate) if frame_rate else None,
        "units_checks": units_reports,
        "cross_sequence_correspondence": cross,
        "sequences": sequences_info,
        "validation": {
            v.sequence_id: {"passed": v.passed, "issues": [dataclasses.asdict(i) for i in v.issues]}
            for v in validations
        },
        "processing_seconds": time.perf_counter() - started,
    }
    metadata_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([dataclasses.asdict(r) for r in all_records]).write_parquet(
        metadata_dir / "manifest.parquet"
    )
    pl.DataFrame(sequences_info).write_parquet(metadata_dir / "sequences.parquet")
    (metadata_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    return summary
