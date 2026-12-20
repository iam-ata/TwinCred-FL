"""
Base model interface for TwinCred-FL intrusion detection classifiers.
"""

from abc import ABC, abstractmethod
from typing import Dict
import torch
import torch.nn as nn


class BaseIDSModel(nn.Module, ABC):
    """Abstract base class for all IDS classifiers."""

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        Args:
            x: Input tensor of shape (batch, num_features) or (batch, 1, num_features).
        Returns:
            Logits tensor of shape (batch, num_classes).
        """
        pass

    @property
    @abstractmethod
    def num_classes(self) -> int:
        pass

    @property
    @abstractmethod
    def num_features(self) -> int:
        pass

    def get_parameter_count(self) -> int:
        """Returns total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def extract_flat_parameters(self) -> torch.Tensor:
        """Extracts all trainable parameters as a single flat 1D tensor."""
        params = [p.detach().view(-1) for p in self.parameters() if p.requires_grad]
        return torch.cat(params)

    def load_flat_parameters(self, flat_params: torch.Tensor) -> None:
        """Loads weights from a flat 1D parameter tensor."""
        offset = 0
        with torch.no_grad():
            for p in self.parameters():
                if p.requires_grad:
                    numel = p.numel()
                    p.copy_(flat_params[offset : offset + numel].view_as(p))
                    offset += numel
