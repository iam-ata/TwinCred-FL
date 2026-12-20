"""
Cryptographic hashing utilities (SHA-256) for TwinCred-FL.
Used for verifying config immutability, dataset split integrity,
model parameter consistency, and checkpoint provenance.
"""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict
import torch


def hash_bytes(data: bytes) -> str:
    """Computes SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def hash_file(file_path: Path) -> str:
    """Computes SHA-256 hex digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def hash_dict(d: Dict[str, Any]) -> str:
    """Computes SHA-256 hex digest of a dictionary with sorted canonical JSON."""
    serialized = json.dumps(d, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def hash_state_dict(state_dict: Dict[str, torch.Tensor]) -> str:
    """
    Computes a canonical SHA-256 hex digest of PyTorch model parameters.
    Extracts contiguous float32 CPU bytes in sorted parameter order.
    """
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        h.update(key.encode("utf-8"))
        tensor = state_dict[key].detach().cpu().to(torch.float32).contiguous()
        h.update(tensor.numpy().tobytes())
    return h.hexdigest()
