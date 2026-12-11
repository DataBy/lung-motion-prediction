"""Export the recurrent forecaster to ONNX and verify parity against PyTorch."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from lung_motion_prediction.infrastructure.serialization.onnx_runtime import OnnxSession

# Documented tolerances for float32 recurrent nets: operation ordering differs between PyTorch
# and ONNX Runtime kernels, so bit-exactness is not expected.
ATOL = 1e-4
RTOL = 1e-3
INPUT_NAME = "coefficient_history"
OUTPUT_NAME = "coefficient_deltas"


class OnnxParityError(RuntimeError):
    """The ONNX model does not reproduce the PyTorch outputs within tolerance."""


@dataclass(frozen=True, slots=True)
class ParityReport:
    max_abs_diff: float
    max_rel_diff: float
    atol: float
    rtol: float
    n_samples: int
    passed: bool


def export_onnx(model: nn.Module, input_steps: int, n_components: int, path: Path, opset: int = 17) -> None:
    model = model.to("cpu").eval()
    dummy = torch.zeros(2, input_steps, n_components)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy,),
        str(path),
        input_names=[INPUT_NAME],
        output_names=[OUTPUT_NAME],
        dynamic_axes={INPUT_NAME: {0: "batch"}, OUTPUT_NAME: {0: "batch"}},
        opset_version=opset,
        dynamo=False,
    )


@torch.no_grad()
def verify_onnx_parity(
    model: nn.Module, path: Path, samples: np.ndarray, atol: float = ATOL, rtol: float = RTOL
) -> ParityReport:
    """Compare PyTorch and ONNX Runtime outputs on ``samples (B, input_steps, K)``."""
    model = model.to("cpu").eval()
    x = np.ascontiguousarray(samples, dtype=np.float32)
    expected = model(torch.from_numpy(x)).numpy()
    session = OnnxSession(path, "cpu")
    actual = session(x)
    if actual.shape != expected.shape:
        raise OnnxParityError(f"shape mismatch: onnx {actual.shape} vs torch {expected.shape}")
    # The inference engine runs with batch size 1; recurrent exports can break across batch sizes.
    single = np.concatenate([session(x[i : i + 1]) for i in range(min(8, x.shape[0]))])
    if not np.allclose(single, expected[: single.shape[0]], atol=atol, rtol=rtol):
        raise OnnxParityError("ONNX output with batch size 1 differs from PyTorch")
    diff = np.abs(actual - expected)
    rel = diff / np.maximum(np.abs(expected), 1e-12)
    passed = bool(np.allclose(actual, expected, atol=atol, rtol=rtol))
    return ParityReport(float(diff.max()), float(rel.max()), atol, rtol, int(x.shape[0]), passed)
