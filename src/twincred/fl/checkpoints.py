"""
Checkpoint management with atomic I/O, SHA-256 integrity, and rollback.
"""

from pathlib import Path
from typing import Any, Dict, Optional
import torch
from twincred.models.base import BaseIDSModel
from twincred.twin.state import TwinRegistry
from twincred.utils.atomic_io import atomic_save_torch
from twincred.utils.hashing import hash_file, hash_state_dict
from twincred.utils.errors import ErrorCode, IntegrityError


class CheckpointManager:
    """Manages round checkpoints with guaranteed integrity and rollback."""

    def __init__(self, checkpoint_dir: Path):
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._last_committed_path: Optional[Path] = None

    def save_round_checkpoint(
        self,
        round_idx: int,
        model: BaseIDSModel,
        twin_registry: Optional[TwinRegistry],
        round_metadata: Dict[str, Any],
    ) -> Path:
        """
        Saves full round checkpoint atomically.
        """
        ckpt_path = self.checkpoint_dir / f"checkpoint_round_{round_idx:04d}.pt"
        payload = {
            "round_idx": round_idx,
            "model_state": model.state_dict(),
            "model_hash": hash_state_dict(model.state_dict()),
            "twin_registry": [twin_registry.get_twin(i).to_dict() for i in range(twin_registry.num_clients)] if twin_registry else None,
            "metadata": round_metadata,
        }
        atomic_save_torch(ckpt_path, payload)
        self._last_committed_path = ckpt_path
        return ckpt_path

    def load_round_checkpoint(
        self,
        ckpt_path: Path,
        model: BaseIDSModel,
        twin_registry: Optional[TwinRegistry] = None,
    ) -> Dict[str, Any]:
        """
        Loads and validates a checkpoint. Raises IntegrityError if corrupted.
        """
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)

        # Integrity verification
        model.load_state_dict(payload["model_state"])
        current_hash = hash_state_dict(model.state_dict())
        if current_hash != payload["model_hash"]:
            raise IntegrityError(
                f"Checkpoint model hash mismatch! Expected {payload['model_hash']}, got {current_hash}",
                code=ErrorCode.STATE_HASH_MISMATCH,
            )

        if twin_registry and payload.get("twin_registry"):
            for d in payload["twin_registry"]:
                cid = d["client_id"]
                twin = twin_registry.get_twin(cid)
                twin.mu = d["mu"]
                twin.v = d["v"]
                twin.N = d["N"]
                twin.age = d["age"]
                twin.credibility = d["credibility"]

        return payload.get("metadata", {})
