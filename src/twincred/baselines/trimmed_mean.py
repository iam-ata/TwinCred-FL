"""
Coordinatewise Trimmed Mean Baseline implementation (Yin et al., 2018).
For m eligible updates, trims floor(0.20 * m) lowest and highest entries
in each parameter coordinate. If m < 5, trimming fraction is 0.
"""

import math
from typing import List
import torch
from twincred.baselines.base import BaseFLBaseline
from twincred.fl.interfaces import ClientUpdate


class CoordinatewiseTrimmedMean(BaseFLBaseline):
    """Robust aggregation via coordinatewise quantile trimming."""

    def __init__(self, trim_fraction: float = 0.20):
        self.trim_fraction = trim_fraction

    @property
    def method_name(self) -> str:
        return "TrimmedMean"

    def aggregate_updates(
        self,
        client_updates: List[ClientUpdate],
        num_classes: int,
        device: torch.device,
    ) -> torch.Tensor:
        m = len(client_updates)
        k = math.floor(self.trim_fraction * m)

        # Stack into [m, num_params]
        stacked = torch.stack([u.update_tensor for u in client_updates], dim=0)

        if k == 0 or m < 5:
            # When m < 5, floor(0.20 * m) == 0: no trimming occurs (untrimmed mean)
            return torch.mean(stacked, dim=0)

        # Sort coordinates along client dimension (dim=0)
        sorted_updates, _ = torch.sort(stacked, dim=0)

        # Retain [k : m - k]
        trimmed = sorted_updates[k : m - k, :]
        return torch.mean(trimmed, dim=0)
