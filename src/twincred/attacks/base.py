"""
Base attack interface for Byzantine and adversarial clients in TwinCred-FL.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional
import torch


class BaseAttack(ABC):
    """Abstract base class for all adversary mechanisms."""

    @property
    @abstractmethod
    def attack_name(self) -> str:
        pass

    @abstractmethod
    def perturb_update(
        self,
        clean_update: torch.Tensor,
        client_id: int,
        round_idx: int,
    ) -> torch.Tensor:
        """Perturbs parameter displacement vector."""
        pass
