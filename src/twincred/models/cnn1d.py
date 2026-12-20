"""
Locked 1D-CNN IDS Classifier for TwinCred-FL.
Contract:
- Channels: 32 -> 64 -> 128 (Conv1d, kernel_size=3, padding=1, ReLU)
- MaxPool1d(2) after layer 1 and layer 2 if spatial dimension allows
- AdaptiveAvgPool1d(1) (Global average pooling)
- Dense 64 with ReLU
- Dropout 0.2
- Linear projection to C_d class logits
- STRICTLY NO BATCHNORM (per authoritative research design)
"""

import torch
import torch.nn as nn
from twincred.models.base import BaseIDSModel


class Compact1DCNN(BaseIDSModel):
    """
    Compact 1D-CNN for tabular IoT network flow classification.
    Expects input shape: [batch, num_features] or [batch, 1, num_features].
    """

    def __init__(self, num_features: int, num_classes: int, dropout_rate: float = 0.2):
        super().__init__()
        self._num_features = num_features
        self._num_classes = num_classes

        # Layer 1: Conv1d 1 -> 32
        self.conv1 = nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2) if num_features >= 4 else nn.Identity()

        # Layer 2: Conv1d 32 -> 64
        self.conv2 = nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(kernel_size=2) if num_features >= 8 else nn.Identity()

        # Layer 3: Conv1d 64 -> 128
        self.conv3 = nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.relu3 = nn.ReLU()

        # Global average pooling: reduces [batch, 128, L] to [batch, 128, 1]
        self.global_pool = nn.AdaptiveAvgPool1d(1)

        # Dense classification head
        self.fc1 = nn.Linear(128, 64)
        self.relu_fc = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_rate)
        self.classifier = nn.Linear(64, num_classes)

    @property
    def num_classes(self) -> int:
        return self._num_classes

    @property
    def num_features(self) -> int:
        return self._num_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Reshape [batch, num_features] -> [batch, 1, num_features] if needed
        if x.dim() == 2:
            x = x.unsqueeze(1)
        elif x.dim() != 3 or x.size(1) != 1:
            raise ValueError(f"Expected input shape [batch, {self._num_features}] or [batch, 1, {self._num_features}], got {x.shape}")

        # Conv blocks
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        x = self.conv3(x)
        x = self.relu3(x)

        # Global pooling -> [batch, 128]
        x = self.global_pool(x).squeeze(-1)

        # Dense head
        x = self.fc1(x)
        x = self.relu_fc(x)
        x = self.dropout(x)
        logits = self.classifier(x)
        return logits
