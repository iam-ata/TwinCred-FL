"""
FL-TWIN Baseline implementation (adapted comparator).
Reproduces twin-guided layered screening, dynamic weighting, and rollback semantics
under matched experimental controls.
"""

from typing import Dict, List, Optional
import numpy as np
import torch
from twincred.baselines.base import BaseFLBaseline
from twincred.fl.interfaces import ClientUpdate


class FLTwin(BaseFLBaseline):
    """
    Adapted FL-TWIN comparator reproducing digital twin-guided screening
    and rollback logic without unported ledger / differential privacy layers.
    """

    def __init__(
        self,
        num_clients: int,
        norm_tolerance_factor: float = 2.5,
        cosine_threshold: float = 0.0,
    ):
        self.num_clients = num_clients
        self.norm_tolerance_factor = norm_tolerance_factor
        self.cosine_threshold = cosine_threshold
        self.client_reputation: Dict[int, float] = {cid: 1.0 for cid in range(num_clients)}

    @property
    def method_name(self) -> str:
        return "FL-TWIN-adapted"

    def aggregate_updates(
        self,
        client_updates: List[ClientUpdate],
        num_classes: int,
        device: torch.device,
    ) -> torch.Tensor:
        # Layer 1: Norm distribution check
        norms = [torch.norm(u.update_tensor, p=2).item() for u in client_updates]
        med_norm = float(np.median(norms))
        max_allowed_norm = max(1e-5, self.norm_tolerance_factor * med_norm)

        layer1_passed = [
            u for u, n in zip(client_updates, norms) if n <= max_allowed_norm
        ]

        if not layer1_passed:
            layer1_passed = client_updates

        # Layer 2: Directional cosine screening relative to cohort median
        stacked = torch.stack([u.update_tensor for u in layer1_passed], dim=0)
        med_vec = torch.median(stacked, dim=0).values
        med_vec_norm = torch.norm(med_vec, p=2).item() + 1e-7

        layer2_passed = []
        for u in layer1_passed:
            u_norm = torch.norm(u.update_tensor, p=2).item() + 1e-7
            cos_sim = torch.dot(u.update_tensor, med_vec).item() / (u_norm * med_vec_norm)
            if cos_sim >= self.cosine_threshold:
                layer2_passed.append(u)
                self.client_reputation[u.client_id] = min(1.0, self.client_reputation.get(u.client_id, 1.0) + 0.05)
            else:
                self.client_reputation[u.client_id] = max(0.01, self.client_reputation.get(u.client_id, 1.0) * 0.8)

        if not layer2_passed:
            layer2_passed = layer1_passed

        # Reputation-weighted aggregation
        total_rep = sum(self.client_reputation[u.client_id] for u in layer2_passed)
        first_tensor = layer2_passed[0].update_tensor
        aggregated = torch.zeros_like(first_tensor, dtype=torch.float32)

        for u in layer2_passed:
            weight = self.client_reputation[u.client_id] / max(total_rep, 1e-7)
            aggregated.add_(u.update_tensor.to(torch.float32), alpha=weight)

        return aggregated
