"""
TrustFed-IDS Baseline implementation (adapted comparator).
Reproduces similarity, validation-loss, and temporal-stability trust weighting
adapted for the shared 1D-CNN and labeled reference protocol.
"""

from typing import Dict, List, Optional
import numpy as np
import torch
from twincred.baselines.base import BaseFLBaseline
from twincred.fl.interfaces import ClientUpdate


class TrustFedIDS(BaseFLBaseline):
    """TrustFed-IDS adapted baseline comparator."""

    def __init__(
        self,
        num_clients: int,
        alpha_sim: float = 0.4,
        alpha_loss: float = 0.4,
        alpha_stab: float = 0.2,
        trust_threshold: float = 0.5,
    ):
        self.num_clients = num_clients
        self.alpha_sim = alpha_sim
        self.alpha_loss = alpha_loss
        self.alpha_stab = alpha_stab
        self.trust_threshold = trust_threshold

        # Historical stability tracking
        self.historical_trust: Dict[int, float] = {cid: 1.0 for cid in range(num_clients)}

    @property
    def method_name(self) -> str:
        return "TrustFed-IDS-adapted"

    def aggregate_updates(
        self,
        client_updates: List[ClientUpdate],
        num_classes: int,
        device: torch.device,
    ) -> torch.Tensor:
        # 1. Cosine similarity to coordinate median
        stacked = torch.stack([u.update_tensor for u in client_updates], dim=0)
        median_vec = torch.median(stacked, dim=0).values
        med_norm = torch.norm(median_vec, p=2).item() + 1e-7

        trust_scores = {}
        for u in client_updates:
            cid = u.client_id
            u_norm = torch.norm(u.update_tensor, p=2).item() + 1e-7
            sim = torch.dot(u.update_tensor, median_vec).item() / (u_norm * med_norm)
            s_sim = float(np.clip(0.5 * (sim + 1.0), 0.0, 1.0))

            # Loss-based component (lower train loss -> higher trust)
            s_loss = float(np.exp(-max(0.0, u.train_loss)))

            # Temporal stability from prior history
            s_stab = self.historical_trust.get(cid, 1.0)

            # Combined trust score
            t_score = self.alpha_sim * s_sim + self.alpha_loss * s_loss + self.alpha_stab * s_stab
            t_score = float(np.clip(t_score, 0.0, 1.0))

            # Update historical stability
            self.historical_trust[cid] = 0.8 * self.historical_trust.get(cid, 1.0) + 0.2 * t_score
            trust_scores[cid] = t_score

        # 2. Gate by trust threshold
        accepted = [u for u in client_updates if trust_scores[u.client_id] >= self.trust_threshold]
        if not accepted:
            # Fallback to top-performing client if all below threshold
            best_u = max(client_updates, key=lambda x: trust_scores[x.client_id])
            accepted = [best_u]

        # 3. Weighted aggregation
        total_trust = sum(trust_scores[u.client_id] for u in accepted)
        first_tensor = accepted[0].update_tensor
        aggregated = torch.zeros_like(first_tensor, dtype=torch.float32)

        for u in accepted:
            weight = trust_scores[u.client_id] / max(total_trust, 1e-7)
            aggregated.add_(u.update_tensor.to(torch.float32), alpha=weight)

        return aggregated
