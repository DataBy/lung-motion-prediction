"""Leakage-free splits: blocked temporal folds within a sequence, or leave-one-subject-out."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lung_motion_prediction.application.preprocessing.windows import Segment


class CorrespondenceError(RuntimeError):
    """Cross-subject training was requested without a verified vertex correspondence."""


@dataclass(frozen=True, slots=True)
class TemporalFold:
    index: int
    train: tuple[Segment, ...]
    val: tuple[Segment, ...]
    test: tuple[Segment, ...]

    def frames(self, part: str) -> set[int]:
        return {f for a, b in getattr(self, part) for f in range(a, b)}


@dataclass(frozen=True, slots=True)
class SubjectFold:
    index: int
    test_subject: str
    val_subject: str
    train_subjects: tuple[str, ...]


def _carve_validation(train: list[Segment], fraction: float, gap: int) -> tuple[list[Segment], list[Segment]]:
    """Take the tail of the longest train segment as validation, separated by a purge gap."""
    if not train or fraction <= 0:
        return train, []
    longest = max(range(len(train)), key=lambda i: train[i][1] - train[i][0])
    start, stop = train[longest]
    total_frames = sum(b - a for a, b in train)
    n_val = max(int(round(fraction * total_frames)), 1)
    cut = stop - n_val
    if cut - gap <= start:
        raise ValueError("segment too short for the requested validation fraction and purge gap")
    remaining = [*train[:longest], (start, cut - gap), *train[longest + 1 :]]
    return remaining, [(cut, stop)]


def blocked_folds(
    n_frames: int, n_folds: int, window_length: int, val_fraction: float = 0.15
) -> list[TemporalFold]:
    """Contiguous test blocks; frames within ``window_length - 1`` of a held-out block are purged.

    Windows are built inside each segment, so no window can contain frames from two splits, and the
    purge additionally removes the autocorrelated context right next to a held-out block.
    """
    if n_folds < 2:
        raise ValueError("n_folds must be >= 2")
    gap = window_length - 1
    edges = [round(i * n_frames / n_folds) for i in range(n_folds + 1)]
    folds: list[TemporalFold] = []
    for i in range(n_folds):
        a, b = edges[i], edges[i + 1]
        train = [seg for seg in ((0, a - gap), (b + gap, n_frames)) if seg[1] - seg[0] >= window_length]
        train, val = _carve_validation(train, val_fraction, gap)
        folds.append(TemporalFold(i, tuple(train), tuple(val), ((a, b),)))
    return folds


def loso_folds(subjects: list[str], correspondence_verified: bool) -> list[SubjectFold]:
    """Leave-one-subject-out. Refuses to run without a verified cross-subject correspondence."""
    if not correspondence_verified:
        raise CorrespondenceError(
            "LOSO requires vertex-wise correspondence across subjects. The dataset provides none "
            "(different vertex counts and independent meshes); register all subjects to a common "
            "reference geometry first and set split.cross_subject_correspondence_verified."
        )
    ordered = sorted(set(subjects))
    if len(ordered) < 3:
        raise ValueError("LOSO with a validation subject needs at least 3 subjects")
    folds = []
    for i, test in enumerate(ordered):
        rest = [s for s in ordered if s != test]
        val = rest[i % len(rest)]  # hyper-parameters are selected on `val`, never on `test`
        folds.append(SubjectFold(i, test, val, tuple(s for s in rest if s != val)))
    return folds


def assert_no_leakage(fold: TemporalFold, window_length: int) -> None:
    """Raise if frames overlap or if two splits are closer than ``window_length`` frames."""
    parts = {name: np.array(sorted(fold.frames(name))) for name in ("train", "val", "test")}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        xa, xb = parts[a], parts[b]
        if xa.size == 0 or xb.size == 0:
            continue
        if np.intersect1d(xa, xb).size:
            raise AssertionError(f"{a} and {b} share frames")
        pos = np.searchsorted(xb, xa)
        left = np.where(pos > 0, xa - xb[np.clip(pos - 1, 0, xb.size - 1)], np.iinfo(np.int64).max)
        right = np.where(pos < xb.size, xb[np.clip(pos, 0, xb.size - 1)] - xa, np.iinfo(np.int64).max)
        if min(left.min(), right.min()) < window_length:
            raise AssertionError(f"{a} and {b} are closer than the window length ({window_length})")
