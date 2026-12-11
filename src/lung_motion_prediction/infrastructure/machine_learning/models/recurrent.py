"""LSTM / GRU forecaster over PCA coefficients.

One class serves both architectures (they differ only in the recurrent cell), which keeps the
code DRY; ``lstm.py``/``gru.py`` modules would only duplicate it.
"""

from __future__ import annotations

import torch
from torch import nn


class RecurrentForecaster(nn.Module):
    """``(B, input_steps, K)`` normalised coefficients -> ``(B, prediction_steps, K)`` normalised
    coefficient *deltas* relative to the last observed step."""

    def __init__(
        self,
        n_components: int,
        prediction_steps: int,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.1,
        architecture: str = "lstm",
    ) -> None:
        super().__init__()
        cells = {"lstm": nn.LSTM, "gru": nn.GRU}
        if architecture not in cells:
            raise ValueError(f"unknown architecture {architecture!r}; expected one of {sorted(cells)}")
        self.n_components = n_components
        self.prediction_steps = prediction_steps
        self.rnn = cells[architecture](
            n_components,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, prediction_steps * n_components),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.rnn(x)
        return self.head(out[:, -1]).view(-1, self.prediction_steps, self.n_components)
