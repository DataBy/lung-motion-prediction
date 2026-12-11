"""Transparent NumPy forward pass of the exported network, with every intermediate tensor.

The ONNX graph is the reference implementation (it is what ``LungMotionPredictor`` runs). This
module recomputes the same function step by step so the UI can show gates, cell and hidden
states. ``parity`` checks it against ONNX Runtime on every traced window.

ONNX LSTM conventions (opset 17, forward direction, default activations):
    gates_t = x_t W^T + h_{t-1} R^T + Wb + Rb, split in the order  i, o, f, c
    i = sigmoid, o = sigmoid, f = sigmoid, g = tanh(c-block)
    C_t = f * C_{t-1} + i * g ;  h_t = o * tanh(C_t)
Head: Gemm(128->128) -> GELU(erf) -> [dropout: identity at inference] -> Gemm(128->H*K).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

F64 = NDArray[np.float64]

_erf = np.vectorize(math.erf, otypes=[np.float64])


def sigmoid(x: F64) -> F64:
    return 0.5 * (1.0 + np.tanh(0.5 * x))  # numerically stable logistic


def gelu(x: F64) -> F64:
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


@dataclass(frozen=True)
class LstmLayer:
    W: F64  # (4H, in)
    R: F64  # (4H, H)
    B: F64  # (8H,)

    @property
    def hidden(self) -> int:
        return int(self.R.shape[1])

    def forward(self, x: F64) -> dict[str, F64]:
        """``x`` (T, in) -> gate activations and states, each (T, H)."""
        h_dim = self.hidden
        bias = self.B[: 4 * h_dim] + self.B[4 * h_dim :]
        pre_x = x @ self.W.T + bias  # input contribution for all steps at once
        h = np.zeros(h_dim)
        c = np.zeros(h_dim)
        rec: dict[str, list[F64]] = {k: [] for k in ("i", "f", "g", "o", "c", "h")}
        for t in range(x.shape[0]):
            z = pre_x[t] + h @ self.R.T
            i = sigmoid(z[0:h_dim])
            o = sigmoid(z[h_dim : 2 * h_dim])
            f = sigmoid(z[2 * h_dim : 3 * h_dim])
            g = np.tanh(z[3 * h_dim : 4 * h_dim])
            c = f * c + i * g
            h = o * np.tanh(c)
            for key, val in (("i", i), ("f", f), ("g", g), ("o", o), ("c", c), ("h", h)):
                rec[key].append(val)
        return {k: np.stack(v) for k, v in rec.items()}


class NetworkTrace:
    """Two stacked LSTM layers + MLP head, reproducing ``RecurrentForecaster`` at inference."""

    def __init__(self, layers: list[LstmLayer], head: list[tuple[F64, F64]], horizon: int, k: int) -> None:
        self.layers, self.head, self.horizon, self.k = layers, head, horizon, k

    @classmethod
    def load(cls, path: str | Path, horizon: int, n_components: int) -> NetworkTrace:
        w = np.load(path)
        layers = [
            LstmLayer(
                w[f"lstm{i}_W"].astype(np.float64),
                w[f"lstm{i}_R"].astype(np.float64),
                w[f"lstm{i}_B"].astype(np.float64),
            )
            for i in range(2)
        ]
        head = [(w[f"head{i}_W"].astype(np.float64), w[f"head{i}_b"].astype(np.float64)) for i in range(2)]
        return cls(layers, head, horizon, n_components)

    def forward(self, z_window: F64) -> dict[str, object]:
        """``z_window`` (T_in, K) standardised coefficients -> full trace and (H, K) deltas."""
        x = np.asarray(z_window, dtype=np.float64)
        layer_traces = []
        for layer in self.layers:
            tr = layer.forward(x)
            layer_traces.append(tr)
            x = tr["h"]
        h_last = x[-1]
        (w0, b0), (w1, b1) = self.head
        pre = h_last @ w0.T + b0
        act = gelu(pre)
        out = act @ w1.T + b1
        return {
            "layers": layer_traces,
            "head_pre": pre,
            "head_act": act,
            "deltas_z": out.reshape(self.horizon, self.k),
        }

    @property
    def n_parameters(self) -> int:
        n = sum(layer.W.size + layer.R.size + layer.B.size for layer in self.layers)
        return int(n + sum(w.size + b.size for w, b in self.head))
