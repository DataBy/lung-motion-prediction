"""Ports the training use case needs from infrastructure (dependency inversion)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from lung_motion_prediction.domain.entities import PcaBasis

FloatArray = NDArray[np.floating]


class TrainedModel(Protocol):
    """A fitted forecaster: standardised windows in, standardised coefficient deltas out."""

    def predict(self, x: FloatArray) -> FloatArray: ...

    def summary(self) -> dict[str, Any]: ...

    @property
    def history(self) -> list[dict[str, float]]: ...

    @property
    def device(self) -> str: ...

    @property
    def architecture(self) -> str: ...


@dataclass(frozen=True, slots=True)
class TrainingBackend:
    """Concrete implementations injected by the composition root."""

    fit_pca: Callable[[FloatArray, int], PcaBasis]
    train: Callable[..., TrainedModel]
    is_main_process: Callable[[], bool]
    barrier: Callable[[], None]
    environment: Callable[[], dict[str, Any]]
