"""PyTorch MLP matching MATLAB train_neural_network layer stack (before softmax)."""

from __future__ import annotations

import torch
import torch.nn as nn


class KOAMLP(nn.Module):
    """
    Linear(16->64) -> BatchNorm1d -> ReLU -> Dropout -> Linear(64->32) -> BatchNorm1d -> ReLU -> Dropout -> Linear(32->C).
    Matches MATLAB stack with mild dropout for generalization when training with a validation split.
    """

    def __init__(self, num_features: int = 16, num_classes: int = 5, dropout: float = 0.15):
        super().__init__()
        d = dropout if dropout and dropout > 0 else 0.0
        self.fc1 = nn.Linear(num_features, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.drop1 = nn.Dropout(d) if d > 0 else nn.Identity()
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.drop2 = nn.Dropout(d) if d > 0 else nn.Identity()
        self.fc3 = nn.Linear(32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.bn1(x)
        x = torch.relu(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = torch.relu(x)
        x = self.drop2(x)
        x = self.fc3(x)
        return x
