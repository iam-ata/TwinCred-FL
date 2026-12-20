"""
Sign-flip Byzantine attack implementation.
Submits scaled opposite-direction displacement: u_attack = -a * u_clean.
"""

import torch
from twincred.attacks.base import BaseAttack


class SignFlipAttack(BaseAttack):
    """Adversary inverting parameter gradients with scaling."""

    def __init__(self, scale: float = 1.5):
        self.scale = scale

    @property
    def attack_name(self) -> str:
        return f"SignFlip(scale={self.scale})"

    def perturb_update(
        self,
        clean_update: torch.Tensor,
        client_id: int,
        round_idx: int,
    ) -> torch.Tensor:
        return -self.scale * clean_update.clone()
