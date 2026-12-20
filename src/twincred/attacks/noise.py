"""
Gaussian update noise Byzantine attack implementation.
Adds zero-mean Gaussian noise calibrated relative to clean update norm.
"""

import torch
from twincred.attacks.base import BaseAttack
from twincred.utils.seeding import derive_client_seed


class GaussianNoiseAttack(BaseAttack):
    """Adversary adding isotropic Gaussian noise to update coordinates."""

    def __init__(self, noise_ratio: float = 0.5, master_seed: int = 42):
        self.noise_ratio = noise_ratio
        self.master_seed = master_seed

    @property
    def attack_name(self) -> str:
        return f"GaussianNoise(ratio={self.noise_ratio})"

    def perturb_update(
        self,
        clean_update: torch.Tensor,
        client_id: int,
        round_idx: int,
    ) -> torch.Tensor:
        seed = derive_client_seed(self.master_seed, client_id, round_idx)
        generator = torch.Generator().manual_seed(seed)

        norm_u = torch.norm(clean_update, p=2).item()
        sigma = (self.noise_ratio * norm_u) / (clean_update.numel() ** 0.5 + 1e-7)

        noise = torch.randn(clean_update.shape, generator=generator) * sigma
        return clean_update + noise
