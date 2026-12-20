"""
Unit tests for utilities: seeding, hashing, and atomic I/O.
"""

import tempfile
from pathlib import Path
import numpy as np
import pytest
import torch
from twincred.utils.seeding import seed_everything, derive_client_seed, LOCKED_SEEDS
from twincred.utils.hashing import hash_bytes, hash_dict, hash_state_dict
from twincred.utils.atomic_io import atomic_write_text, atomic_write_json
from twincred.utils.device import get_device, get_device_info


def test_seed_determinism():
    seed_everything(42)
    t1 = torch.randn(5)
    seed_everything(42)
    t2 = torch.randn(5)
    assert torch.equal(t1, t2)


def test_hashing_consistency():
    d1 = {"b": 2, "a": 1}
    d2 = {"a": 1, "b": 2}
    assert hash_dict(d1) == hash_dict(d2)

    t = torch.tensor([1.0, 2.0], dtype=torch.float32)
    h1 = hash_state_dict({"weight": t})
    h2 = hash_state_dict({"weight": t})
    assert h1 == h2


def test_atomic_io():
    with tempfile.TemporaryDirectory() as td:
        tmp_dir = Path(td)
        target = tmp_dir / "test.txt"
        atomic_write_text(target, "hello world")
        assert target.exists()
        assert target.read_text(encoding="utf-8") == "hello world"

        json_target = tmp_dir / "test.json"
        atomic_write_json(json_target, {"key": "value"})
        assert json_target.exists()


def test_device_selection():
    dev = get_device(prefer_cuda=False)
    assert dev.type == "cpu"
    info = get_device_info()
    assert info.device_type in ("cpu", "cuda")
