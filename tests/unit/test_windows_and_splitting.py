from __future__ import annotations

import numpy as np
import pytest

from lung_motion_prediction.application.preprocessing.splitting import (
    CorrespondenceError,
    TemporalFold,
    assert_no_leakage,
    blocked_folds,
    loso_folds,
)
from lung_motion_prediction.application.preprocessing.windows import (
    frames_to_seconds,
    make_windows,
    window_starts,
)


def test_window_shapes_and_content() -> None:
    series = np.arange(20, dtype=float)[:, None] * np.ones((1, 3))
    x, y, first = make_windows(series, [(0, 20)], input_steps=5, prediction_steps=2, stride=3)
    assert x.shape == (len(first), 5, 3) and y.shape == (len(first), 2, 3)
    assert first.tolist() == [0, 3, 6, 9, 12]
    assert np.all(y[:, 0, 0] == first + 5) and np.all(y[:, 1, 0] == first + 6)


def test_windows_never_cross_segment_boundaries() -> None:
    series = np.arange(100, dtype=float)[:, None]
    segments = [(0, 30), (50, 90)]
    x, y, _ = make_windows(series, segments, 6, 3)
    allowed = set(range(0, 30)) | set(range(50, 90))
    assert set(np.concatenate([x.ravel(), y.ravel()]).astype(int)) <= allowed
    for w in range(x.shape[0]):  # each window lies fully inside one segment
        values = np.concatenate([x[w, :, 0], y[w, :, 0]])
        assert (values.max() < 30) or (values.min() >= 50)


def test_short_segments_yield_no_windows_and_bad_args_fail() -> None:
    series = np.zeros((10, 2))
    x, _, first = make_windows(series, [(0, 5)], 4, 3)
    assert x.shape[0] == 0 and first.size == 0
    assert window_starts(5, 4, 3, 1).size == 0
    with pytest.raises(ValueError):
        make_windows(series, [(0, 50)], 2, 1)
    with pytest.raises(ValueError):
        window_starts(10, 0, 1, 1)


def test_frames_to_seconds_only_with_known_time_step() -> None:
    assert frames_to_seconds(9, 0.5) == 4.5
    assert frames_to_seconds(9, None) is None


@pytest.mark.parametrize("n_frames,n_folds,window", [(300, 5, 12), (160, 4, 11), (1500, 5, 20)])
def test_blocked_folds_have_no_leakage(n_frames: int, n_folds: int, window: int) -> None:
    folds = blocked_folds(n_frames, n_folds, window, 0.15)
    assert len(folds) == n_folds
    tests = [f.frames("test") for f in folds]
    assert set().union(*tests) == set(range(n_frames)) and sum(len(t) for t in tests) == n_frames
    for fold in folds:
        assert_no_leakage(fold, window)
        assert fold.train and fold.val and fold.test


def test_leakage_check_detects_overlap_and_proximity() -> None:
    overlap = TemporalFold(0, ((0, 50),), ((40, 60),), ((70, 90),))
    with pytest.raises(AssertionError, match="share frames"):
        assert_no_leakage(overlap, 10)
    close = TemporalFold(0, ((0, 50),), ((52, 60),), ((70, 90),))
    with pytest.raises(AssertionError, match="closer"):
        assert_no_leakage(close, 10)


def test_loso_is_blocked_without_verified_correspondence() -> None:
    subjects = [f"MRI{i}" for i in range(1, 6)]
    with pytest.raises(CorrespondenceError):
        loso_folds(subjects, correspondence_verified=False)


def test_loso_holds_out_each_subject_and_keeps_validation_separate() -> None:
    subjects = [f"MRI{i}" for i in range(1, 6)]
    folds = loso_folds(subjects, correspondence_verified=True)
    assert sorted(f.test_subject for f in folds) == subjects
    for f in folds:
        assert f.test_subject not in f.train_subjects and f.val_subject != f.test_subject
        assert f.val_subject not in f.train_subjects
        assert set(f.train_subjects) | {f.val_subject, f.test_subject} == set(subjects)
    with pytest.raises(ValueError):
        loso_folds(["a", "b"], True)
