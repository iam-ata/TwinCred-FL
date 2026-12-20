"""
Federated Client implementation for TwinCred-FL and Baselines (Equation eq:local).
Enforces:
- Adam optimizer, LR = 1e-3
- Batch size = 128
- Local epochs = 2
- Optimizer state reset per round for cross-method comparability
"""

from typing import Optional
import copy
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from twincred.models.base import BaseIDSModel
from twincred.fl.interfaces import ClientUpdate
from twincred.utils.hashing import hash_state_dict


class FLClient:
    """Standardized federated learning client."""

    def __init__(
        self,
        client_id: int,
        learning_rate: float = 1e-3,
        batch_size: int = 128,
        local_epochs: int = 2,
    ):
        self.client_id = client_id
        self.lr = learning_rate
        self.batch_size = batch_size
        self.local_epochs = local_epochs
        self.criterion = nn.CrossEntropyLoss()

    def train(
        self,
        global_model: BaseIDSModel,
        features: torch.Tensor,
        labels: torch.Tensor,
        round_idx: int,
        device: torch.device,
    ) -> ClientUpdate:
        """
        Executes local training and returns flat displacement u_{i,t}.
        """
        # Record base parameters and base model hash
        base_hash = hash_state_dict(global_model.state_dict())
        local_model = copy.deepcopy(global_model).to(device)
        local_model.train()

        base_flat = global_model.extract_flat_parameters().to(device)

        # Fresh Adam optimizer instance per round
        optimizer = torch.optim.Adam(local_model.parameters(), lr=self.lr)

        dataset = TensorDataset(features, labels)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True, drop_last=False)

        total_loss = 0.0
        num_batches = 0

        for epoch in range(self.local_epochs):
            for batch_x, batch_y in loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)

                optimizer.zero_grad()
                logits = local_model(batch_x)
                loss = self.criterion(logits, batch_y)
                loss.backward()
                optimizer.step()

                total_loss += loss.item()
                num_batches += 1

        avg_loss = total_loss / max(1, num_batches)
        trained_flat = local_model.extract_flat_parameters()

        # Displacement vector u_{i,t} = theta_client - theta_global
        update_tensor = (trained_flat - base_flat).detach().cpu()
        is_finite = bool(torch.isfinite(update_tensor).all().item())

        return ClientUpdate(
            client_id=self.client_id,
            round_idx=round_idx,
            num_samples=len(features),
            update_tensor=update_tensor,
            base_model_hash=base_hash,
            is_finite=is_finite,
            train_loss=avg_loss,
        )
