"""
Baseline MLP IDS Classifier for architecture sensitivity comparisons.
"""

import torch
import torch.nn as nn
from twincred.models.base import BaseIDSModel


class BaselineMLP(BaseIDSModel):
    """
    Standard MLP classifier for tabular flows.
    Architecture: num_features -> 128 -> 64 -> num_classes with Dropout 0.2, no BatchNorm.
    """

    def __init__(self, num_features: int, num_classes: int, dropout_rate: float = 0.2):
        super().__init__()
        self._num_features = num_features
        self._num_classes = num_classes

        self.net = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(64, num_classes),
        )

    @property
    def num_classes(self) -> int:
        return self._num_classes

    @property
    def num_features(self) -> int:
        return self._num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3 and x.size(1) == 1:
            x = x.squeeze(1)
        elif x.dim() != 2:
            raise ValueError(f"Expected 2D tensor [batch, {self._num_features}], got shape {x.shape}")
        return self.net(x)
