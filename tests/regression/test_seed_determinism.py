"""
Regression tests verifying deterministic initialization across the five locked seeds [7, 11, 17, 23, 31].
"""

import pytest
import torch
from twincred.models.cnn1d import Compact1DCNN
from twincred.utils.seeding import seed_everything, LOCKED_SEEDS
from twincred.utils.hashing import hash_state_dict


def test_locked_seed_initialization_determinism():
    for seed in LOCKED_SEEDS:
        seed_everything(seed)
        m1 = Compact1DCNN(num_features=46, num_classes=8)
        h1 = hash_state_dict(m1.state_dict())

        seed_everything(seed)
        m2 = Compact1DCNN(num_features=46, num_classes=8)
        h2 = hash_state_dict(m2.state_dict())

        assert h1 == h2, f"Seed {seed} failed bitwise deterministic initialization!"


def test_different_seeds_produce_different_weights():
    seed_everything(7)
    m1 = Compact1DCNN(num_features=46, num_classes=8)
    h1 = hash_state_dict(m1.state_dict())

    seed_everything(11)
    m2 = Compact1DCNN(num_features=46, num_classes=8)
    h2 = hash_state_dict(m2.state_dict())

    assert h1 != h2, "Seeds 7 and 11 unexpectedly produced identical weights!"
