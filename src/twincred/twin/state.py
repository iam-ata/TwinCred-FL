"""
Digital twin per-client state and lifecycle management (Equations eq:twin_v3, eq:robust_ema_mean_v3, eq:robust_ema_var_v3).
Authoritative state definition:
    T_{i,t} = (mu_{i,t}, v_{i,t}, N_{i,t}, A_{i,t}, kappa_{i,t}, h_{i,t})
where:
    mu_{i,t} in R^{C_d}: classwise effect EMA mean
    v_{i,t} in R^{C_d}: classwise effect EMA variance
    N_{i,t}: committed observation count
    A_{i,t}: age (rounds since last committed update)
    kappa_{i,t}: current credibility score (in [kappa_min, 1.0])
    h_{i,t}: provenance hash of the last verified global checkpoint / config
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import copy
import numpy as np
import torch
from twincred.utils.hashing import hash_dict


@dataclass
class ClientTwin:
    client_id: int
    num_classes: int
    mu: np.ndarray             # shape [C_d]
    v: np.ndarray              # shape [C_d]
    N: int = 0                 # committed observation count
    age: int = 0               # rounds since last participation
    credibility: float = 1.0   # kappa in [0.01, 1.0]
    last_checkpoint_hash: str = ""
    history_provenance: List[str] = field(default_factory=list)

    @classmethod
    def initialize(
        cls,
        client_id: int,
        num_classes: int,
        initial_credibility: float = 1.0,
        initial_mu: Optional[np.ndarray] = None,
        initial_v: Optional[np.ndarray] = None,
    ) -> "ClientTwin":
        mu = np.array(initial_mu, dtype=np.float64) if initial_mu is not None else np.zeros(num_classes, dtype=np.float64)
        v = np.array(initial_v, dtype=np.float64) if initial_v is not None else np.ones(num_classes, dtype=np.float64)
        return cls(
            client_id=client_id,
            num_classes=num_classes,
            mu=mu,
            v=v,
            N=0,
            age=0,
            credibility=initial_credibility,
            last_checkpoint_hash="",
            history_provenance=[],
        )

    def is_cold_start(self, n_min: int = 3) -> bool:
        """Determines if the client twin has fewer than N_min committed observations."""
        return self.N < n_min

    def increment_age(self) -> None:
        """Increments age by 1 round (Equation eq:freshness_v3 factor)."""
        self.age += 1

    def update_effects_ema(
        self,
        z_effects: np.ndarray,
        zeta: float = 0.20,
        psi: float = 3.0,
        v_min: float = 1e-4,
        checkpoint_hash: str = "",
        use_clipped_residual: bool = True,
    ) -> None:
        """
        Updates effect mean and variance using robust clipped-residual EMA
        (Equations eq:robust_ema_mean_v3, eq:robust_ema_var_v3).
        Only called upon successful commit of an accepted round.
        """
        if len(z_effects) != self.num_classes:
            raise ValueError(f"Effect vector length {len(z_effects)} does not match num_classes {self.num_classes}")

        r_c = z_effects - self.mu

        if use_clipped_residual:
            # Clipped residual: r_bar = clip(r, -psi, psi)
            r_bar = np.clip(r_c, -psi, psi)
        else:
            # Ablation A8: unclipped standard residual
            r_bar = r_c

        # Equation eq:robust_ema_mean_v3: mu_{t+1} = mu_t + zeta * r_bar
        self.mu = self.mu + zeta * r_bar

        # Equation eq:robust_ema_var_v3: v_{t+1} = max(v_min, (1 - zeta) * [v_t + zeta * (r_bar)^2])
        v_tentative = (1.0 - zeta) * (self.v + zeta * (r_bar ** 2))
        self.v = np.maximum(v_min, v_tentative)

        self.N += 1
        self.age = 0
        self.last_checkpoint_hash = checkpoint_hash
        self.history_provenance.append(checkpoint_hash)

    def to_dict(self) -> Dict:
        return {
            "client_id": self.client_id,
            "num_classes": self.num_classes,
            "mu": self.mu.tolist(),
            "v": self.v.tolist(),
            "N": self.N,
            "age": self.age,
            "credibility": float(self.credibility),
            "last_checkpoint_hash": self.last_checkpoint_hash,
            "history_provenance": list(self.history_provenance),
        }

    @classmethod
    def from_dict(cls, d: Dict) -> "ClientTwin":
        twin = cls(
            client_id=d["client_id"],
            num_classes=d["num_classes"],
            mu=np.array(d["mu"], dtype=np.float64),
            v=np.array(d["v"], dtype=np.float64),
            N=d["N"],
            age=d["age"],
            credibility=d["credibility"],
            last_checkpoint_hash=d.get("last_checkpoint_hash", ""),
            history_provenance=d.get("history_provenance", []),
        )
        return twin


class TwinRegistry:
    """Manages transactional twin states across clients with atomic commit and rollback."""

    def __init__(self, num_clients: int, num_classes: int):
        self.num_clients = num_clients
        self.num_classes = num_classes
        self._twins: Dict[int, ClientTwin] = {
            cid: ClientTwin.initialize(cid, num_classes) for cid in range(num_clients)
        }
        self._snapshot: Optional[Dict[int, ClientTwin]] = None

    def get_twin(self, client_id: int) -> ClientTwin:
        if client_id not in self._twins:
            self._twins[client_id] = ClientTwin.initialize(client_id, self.num_classes)
        return self._twins[client_id]

    def create_snapshot(self) -> None:
        """Saves tentative copy of all twin states before round evaluation."""
        self._snapshot = {cid: copy.deepcopy(twin) for cid, twin in self._twins.items()}

    def commit(self) -> None:
        """Commits tentative twin states upon guard acceptance."""
        self._snapshot = None

    def rollback(self) -> None:
        """Restores previous twin states upon guard failure or round abort."""
        if self._snapshot is not None:
            self._twins = self._snapshot
            self._snapshot = None
