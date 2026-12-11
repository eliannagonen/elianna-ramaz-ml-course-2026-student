"""HW04 - Neural Networks.

Implement the spec in spec.pdf. The public API of this file is:

    Dropout    (custom nn.Module - inverted dropout)
    MLP        (configurable feedforward network)

Restrictions: no nn.Dropout, no sklearn.neural_network.

Run tests:   uv run pytest
Check score: uv run python score.py
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Dropout(nn.Module):
    def __init__(self, p: float) -> None:
        super().__init__()
        if p >= 1 or p < 0:
            raise ValueError("p is outside the interval")

        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p > 0 and self.training == True:
            random_tensor = torch.rand_like(x)
            return torch.where(random_tensor > self.p, x/(1-self.p), 0)
        else:
            return x


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: list[int], output_dim: int, dropout_p: float = 0.0, use_batchnorm: bool = False) -> None:
        super().__init__()
        layers = []
        layers.append(nn.Flatten())

        previous_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(previous_dim, h))
            previous_dim = h

            if use_batchnorm == True:
                layers.append(nn.BatchNorm1d(h))
            
            layers.append(nn.ReLU())

            if dropout_p > 0:
                layers.append(Dropout(p=dropout_p))

        layers.append(nn.Linear(previous_dim, output_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)