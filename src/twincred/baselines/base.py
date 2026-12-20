"""
Base class for external FL Baselines.
Shares identical interface, training budget, model initialization, and data allocations.
"""

from abc import abstractmethod
from typing import List, Optional
import time
import torch
from twincred.fl.interfaces import ClientUpdate, IFLMethod, RoundResult
from twincred.models.base import BaseIDSModel
from twincred.utils.hashing import hash_state_dict


class BaseFLBaseline(IFLMethod):
    """Abstract base class for the four locked external comparators."""

    @property
    @abstractmethod
    def method_name(self) -> str:
        pass

    @abstractmethod
    def aggregate_updates(
        self,
        client_updates: List[ClientUpdate],
        num_classes: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Computes aggregate parameter displacement vector."""
        pass

    def aggregate_round(
        self,
        global_model: BaseIDSModel,
        client_updates: List[ClientUpdate],
        round_idx: int,
        device: torch.device,
        **kwargs,
    ) -> RoundResult:
        start_time = time.perf_counter()

        current_model_hash = hash_state_dict(global_model.state_dict())
        num_params = global_model.get_parameter_count()
        selected_ids = [u.client_id for u in client_updates]

        # Filter protocol validity
        protocol_valid = []
        protocol_invalid = []
        protocol_reasons = {}
        valid_updates = []

        for u in client_updates:
            is_valid, reason = u.validate_envelope(
                current_round=round_idx,
                expected_model_hash=current_model_hash,
                expected_num_params=num_params,
            )
            if is_valid:
                protocol_valid.append(u.client_id)
                valid_updates.append(u)
            else:
                protocol_invalid.append(u.client_id)
                protocol_reasons[u.client_id] = reason

        if not valid_updates:
            overhead = time.perf_counter() - start_time
            return RoundResult(
                round_idx=round_idx,
                method_name=self.method_name,
                selected_clients=selected_ids,
                protocol_valid_clients=[],
                protocol_invalid_clients=selected_ids,
                protocol_rejection_reasons=protocol_reasons,
                eligible_clients=[],
                poison_rejected_clients=[],
                guard_accepted=False,
                selected_eta=None,
                round_duration_sec=overhead,
                server_overhead_sec=overhead,
                round_metrics={"skip_reason": "no_valid_updates"},
            )

        # Compute aggregate displacement
        d_t = self.aggregate_updates(valid_updates, global_model.num_classes, device)

        # Apply update directly to global model
        flat_params = global_model.extract_flat_parameters()
        global_model.load_flat_parameters(flat_params + d_t.to(flat_params.device))

        overhead = time.perf_counter() - start_time
        return RoundResult(
            round_idx=round_idx,
            method_name=self.method_name,
            selected_clients=selected_ids,
            protocol_valid_clients=protocol_valid,
            protocol_invalid_clients=protocol_invalid,
            protocol_rejection_reasons=protocol_reasons,
            eligible_clients=protocol_valid,
            poison_rejected_clients=[],
            guard_accepted=True,
            selected_eta=1.0,
            round_duration_sec=overhead,
            server_overhead_sec=overhead,
            round_metrics={"num_aggregated": len(valid_updates)},
        )
