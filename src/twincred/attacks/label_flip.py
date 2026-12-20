"""
Label-flipping data poisoning attack implementation.
Flips training labels on attacker-owned local data according to a fixed mapping.
Never alters test set labels.
"""

from typing import Dict, Optional, Tuple
import torch


class LabelFlipPoisoner:
    """Poisoner that modifies local training targets before optimization."""

    def __init__(
        self,
        mapping: Dict[int, int],
        flip_ratio: float = 0.50,
        base_seed: int = 42,
    ):
        self.mapping = mapping
        self.flip_ratio = float(flip_ratio)
        self.base_seed = base_seed
        self.last_flip_audit: Dict[str, int] = {}

    def poison_labels(
        self,
        labels: torch.Tensor,
        client_id: int,
        round_idx: int,
    ) -> torch.Tensor:
        """
        Deterministically flips flip_ratio of matching source-class labels without replacement.
        """
        poisoned = labels.clone()
        rng = torch.Generator()
        rng.manual_seed(self.base_seed + client_id * 10000 + round_idx)
        
        total_flipped = 0
        for src_class, tgt_class in self.mapping.items():
            matching_indices = (labels == src_class).nonzero(as_tuple=True)[0]
            n_match = len(matching_indices)
            if n_match == 0:
                continue

            if self.flip_ratio >= 1.0:
                n_flip = n_match
                chosen = matching_indices
            else:
                n_flip = int(round(n_match * self.flip_ratio))
                if self.flip_ratio > 0.0 and n_flip == 0 and n_match > 0:
                    n_flip = 1
                perm = torch.randperm(n_match, generator=rng)[:n_flip]
                chosen = matching_indices[perm]

            poisoned[chosen] = tgt_class
            total_flipped += n_flip
            self.last_flip_audit[f"src_{src_class}_to_{tgt_class}"] = n_flip

        self.last_flip_audit["total_flipped"] = total_flipped
        return poisoned
