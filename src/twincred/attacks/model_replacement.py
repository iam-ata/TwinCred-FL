"""
True Model Replacement attack implementation (Bagdasaryan et al., 2020 / UPDATE.md Eq 8.5).
For a colluding attacker set M with known or estimated aggregation weights:
    v* = (Delta* - sum_{j not in M} w_j * u_j) / (sum_{i in M} w_i)
where Delta* is a predeclared target aggregate displacement.
"""

from typing import Dict, List, Optional
import torch
from twincred.attacks.base import BaseAttack


class ModelReplacementAttack(BaseAttack):
    """
    True white-box / targeted aggregate-replacement attack.
    Constructs malicious update v* to force the server's aggregated displacement towards Delta*.
    """

    def __init__(
        self,
        target_displacement: torch.Tensor,
        attacker_ids: Optional[List[int]] = None,
    ):
        self.target_displacement = target_displacement
        self.attacker_ids = set(attacker_ids) if attacker_ids else set()

    @property
    def attack_name(self) -> str:
        return "ModelReplacement"

    def compute_coordinated_replacement(
        self,
        honest_updates: Dict[int, torch.Tensor],
        aggregation_weights: Optional[Dict[int, float]] = None,
        attacker_ids: Optional[List[int]] = None,
    ) -> torch.Tensor:
        """
        Computes v* = (Delta* - sum_{j not in M} w_j u_j) / sum_{i in M} w_i.
        """
        m_set = set(attacker_ids) if attacker_ids else self.attacker_ids
        if not m_set:
            # Fallback if attacker IDs not declared
            return self.target_displacement.clone()

        num_attackers = len(m_set)
        num_honest = len(honest_updates)
        total_clients = num_attackers + num_honest

        if aggregation_weights is not None:
            w_honest_sum = sum(aggregation_weights.get(j, 1.0 / total_clients) for j in honest_updates.keys())
            w_mal_sum = sum(aggregation_weights.get(i, 1.0 / total_clients) for i in m_set)
            
            honest_weighted = torch.zeros_like(self.target_displacement)
            for j, u_j in honest_updates.items():
                honest_weighted += aggregation_weights.get(j, 1.0 / total_clients) * u_j
        else:
            # Equal weighting approximation w_k = 1 / m
            w_mal_sum = float(num_attackers) / float(total_clients)
            honest_weighted = torch.zeros_like(self.target_displacement)
            for j, u_j in honest_updates.items():
                honest_weighted += (1.0 / float(total_clients)) * u_j

        w_mal_sum = max(w_mal_sum, 1e-6)
        v_star = (self.target_displacement - honest_weighted) / w_mal_sum
        return v_star

    def perturb_update(
        self,
        clean_update: torch.Tensor,
        client_id: int,
        round_idx: int,
        coordinated_v_star: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Submits coordinated replacement vector v* if provided, else target displacement."""
        if coordinated_v_star is not None:
            return coordinated_v_star.clone()
        if self.target_displacement is not None:
            return self.target_displacement.clone()
        return clean_update.clone()
