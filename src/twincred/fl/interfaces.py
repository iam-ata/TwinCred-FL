"""
Shared interfaces, data contracts, and abstract protocols for TwinCred-FL and Baselines.
Separates protocol validity checks from learned adversarial screening.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import torch
from twincred.models.base import BaseIDSModel


@dataclass(frozen=True)
class ClientUpdate:
    """Authenticated client update envelope."""
    client_id: int
    round_idx: int
    num_samples: int
    update_tensor: torch.Tensor # flat parameter displacement u_{i,t} = theta_client - theta_global
    base_model_hash: str
    is_finite: bool
    protocol_version: str = "v1.0"
    client_token: str = "auth_valid_mock"
    train_loss: float = 0.0

    def validate_envelope(self, current_round: int, expected_model_hash: str, expected_num_params: int) -> Tuple[bool, str]:
        """
        Validates envelope integrity before algorithmic screening.
        Fail-closed on:
        - Round mismatch (stale update)
        - Base model hash mismatch
        - Non-finite parameter values
        - Dimension/shape mismatch
        - Invalid token/identity
        """
        if self.round_idx != current_round:
            return False, f"Round mismatch: expected {current_round}, got {self.round_idx}"
        if self.base_model_hash != expected_model_hash:
            return False, f"Model version hash mismatch: expected {expected_model_hash[:8]}, got {self.base_model_hash[:8]}"
        if not self.is_finite or not torch.isfinite(self.update_tensor).all().item():
            return False, "Non-finite parameter values (NaN or Inf) detected"
        if self.update_tensor.numel() != expected_num_params:
            return False, f"Parameter count mismatch: expected {expected_num_params}, got {self.update_tensor.numel()}"
        if not self.client_token.startswith("auth_valid"):
            return False, "Client token authentication failed"
        return True, ""


@dataclass
class RoundResult:
    """Full immutable record of round outcomes."""
    round_idx: int
    method_name: str
    selected_clients: List[int]
    protocol_valid_clients: List[int]
    protocol_invalid_clients: List[int]
    protocol_rejection_reasons: Dict[int, str]
    eligible_clients: List[int]
    poison_rejected_clients: List[int]
    guard_accepted: bool
    selected_eta: Optional[float]
    round_duration_sec: float
    server_overhead_sec: float
    client_risks: Dict[int, float] = field(default_factory=dict)
    client_harms: Dict[int, float] = field(default_factory=dict)
    client_innovations: Dict[int, Any] = field(default_factory=dict)
    client_weights: Dict[int, float] = field(default_factory=dict)
    clipping_audit: Dict[int, Dict] = field(default_factory=dict)
    guard_audit: Dict[str, Any] = field(default_factory=dict)
    round_metrics: Dict[str, Any] = field(default_factory=dict)


class IFLMethod(ABC):
    """Standard interface implemented by TwinCred-FL and all four baselines."""

    @property
    @abstractmethod
    def method_name(self) -> str:
        pass

    @abstractmethod
    def aggregate_round(
        self,
        global_model: BaseIDSModel,
        client_updates: List[ClientUpdate],
        round_idx: int,
        device: torch.device,
        **kwargs,
    ) -> RoundResult:
        pass
