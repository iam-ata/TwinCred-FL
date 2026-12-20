"""
Round Manager executing high-level federated rounds and orchestrating participants.
"""

from typing import Dict, List, Optional, Tuple
import time
import numpy as np
import torch
from twincred.fl.client import FLClient
from twincred.fl.interfaces import ClientUpdate, IFLMethod, RoundResult
from twincred.models.base import BaseIDSModel


class RoundManager:
    """Orchestrates synchronous federated learning rounds."""

    def __init__(
        self,
        method: IFLMethod,
        clients: Dict[int, FLClient],
        device: torch.device,
    ):
        self.method = method
        self.clients = clients
        self.device = device

    def execute_round(
        self,
        global_model: BaseIDSModel,
        client_data: Dict[int, Tuple[torch.Tensor, torch.Tensor]],
        round_idx: int,
        selected_client_ids: Optional[List[int]] = None,
    ) -> RoundResult:
        """
        Executes a single synchronous round:
        1. Selects participating clients (100% or sub-sampled).
        2. Dispatches training to each selected client.
        3. Collects updates u_{i,t}.
        4. Invokes method.aggregate_round().
        """
        if selected_client_ids is None:
            selected_client_ids = sorted(list(self.clients.keys()))

        # Client local training
        client_updates: List[ClientUpdate] = []
        for cid in selected_client_ids:
            client = self.clients[cid]
            feat, lab = client_data[cid]
            update = client.train(
                global_model=global_model,
                features=feat,
                labels=lab,
                round_idx=round_idx,
                device=self.device,
            )
            client_updates.append(update)

        # Server-side screening and aggregation
        result = self.method.aggregate_round(
            global_model=global_model,
            client_updates=client_updates,
            round_idx=round_idx,
            device=self.device,
        )
        return result
