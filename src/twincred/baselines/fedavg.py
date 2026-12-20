"""
FedAvg Baseline implementation (McMahan et al., 2017).
Computes sample-count weighted averaging of parameter displacements.
"""

from typing import List
import torch
from twincred.baselines.base import BaseFLBaseline
from twincred.fl.interfaces import ClientUpdate


class FedAvg(BaseFLBaseline):
    """Canonical Federated Averaging comparator without Byzantine filtering."""

    @property
    def method_name(self) -> str:
        return "FedAvg"

    def aggregate_updates(
        self,
        client_updates: List[ClientUpdate],
        num_classes: int,
        device: torch.device,
    ) -> torch.Tensor:
        total_samples = sum(u.num_samples for u in client_updates)
        first_tensor = client_updates[0].update_tensor
        aggregated = torch.zeros_like(first_tensor, dtype=torch.float32)

        for u in client_updates:
            weight = u.num_samples / total_samples
            aggregated.add_(u.update_tensor.to(torch.float32), alpha=weight)

        return aggregated
