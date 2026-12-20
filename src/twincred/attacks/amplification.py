"""
Update amplification attack implementation (distinct from true model replacement).
Scales the local displacement vector by a constant factor (e.g. 2x, 5x).
"""

import torch
from twincred.attacks.base import BaseAttack


class UpdateAmplificationAttack(BaseAttack):
    """Scales local displacement by a fixed amplification factor (e.g., 2.0x, 5.0x)."""

    def __init__(self, scale_factor: float = 2.0):
        self.scale_factor = float(scale_factor)

    @property
    def attack_name(self) -> str:
        return f"UpdateAmplification(scale={self.scale_factor})"

    def perturb_update(
        self,
        clean_update: torch.Tensor,
        client_id: int,
        round_idx: int,
    ) -> torch.Tensor:
        return self.scale_factor * clean_update.clone()
