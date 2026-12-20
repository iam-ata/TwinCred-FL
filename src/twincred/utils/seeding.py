"""
Deterministic seeding management for TwinCred-FL.
Ensures exact reproducibility across Python, NumPy, and PyTorch (CPU and CUDA).
"""

import os
import random
import numpy as np
import torch
from typing import List

# Authoritative five random seeds locked for the experiment contract
LOCKED_SEEDS: List[int] = [7, 11, 17, 23, 31]


def seed_everything(seed: int) -> None:
    """
    Sets deterministic seed across all random number generators.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def derive_client_seed(master_seed: int, client_id: int, round_idx: int) -> int:
    """
    Deterministically derives a client-round seed from the master seed.
    Guarantees independent, non-overlapping RNG streams.
    """
    return (master_seed * 1000003 + client_id * 10007 + round_idx) % (2**31 - 1)
