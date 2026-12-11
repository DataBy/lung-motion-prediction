"""ONNX Runtime session wrapper (the only dependency the inference engine needs)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from numpy.typing import NDArray


class OnnxSession:
    def __init__(self, path: Path, device: str = "cpu") -> None:
        available = ort.get_available_providers()
        if device.startswith("cuda"):
            if "CUDAExecutionProvider" not in available:
                raise RuntimeError(f"CUDA requested but ONNX Runtime providers are {available}")
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]
        self._session = ort.InferenceSession(str(path), providers=providers)
        self._input = self._session.get_inputs()[0].name
        self.providers: list[str] = list(self._session.get_providers())

    def __call__(self, x: NDArray[np.float32]) -> NDArray[np.float32]:
        out = self._session.run(None, {self._input: np.ascontiguousarray(x, dtype=np.float32)})[0]
        return np.asarray(out, dtype=np.float32)
