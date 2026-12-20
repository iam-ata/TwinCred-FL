"""
System resource and overhead instrumentation for TwinCred-FL.
Measures wall-clock time, peak process memory via psutil, and model bytes transferred.
"""

import os
import psutil
from typing import Dict
import torch
from twincred.models.base import BaseIDSModel


def get_process_memory_mb() -> float:
    """Returns current process RSS memory in MB."""
    process = psutil.Process(os.getpid())
    return float(process.memory_info().rss / (1024 * 1024))


def compute_model_transfer_bytes(model: BaseIDSModel) -> int:
    """Computes serialized byte size of the trainable parameter vector."""
    flat_params = model.extract_flat_parameters()
    return flat_params.element_size() * flat_params.nelement()
