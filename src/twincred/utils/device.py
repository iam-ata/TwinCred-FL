"""
Device selection and hardware verification for TwinCred-FL.
Ensures deterministic torch backend settings and logs hardware state.
"""

import os
import torch
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class DeviceInfo:
    device_type: str
    device_name: str
    cuda_available: bool
    cuda_version: Optional[str]
    device_count: int
    memory_total_mb: Optional[float]


def get_device(prefer_cuda: bool = True) -> torch.device:
    """
    Selects computation device deterministically.
    Enforces deterministic cuDNN flags if CUDA is selected.
    """
    if prefer_cuda and torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        device = torch.device("cpu")
    return device


def get_device_info() -> DeviceInfo:
    """Returns immutable snapshot of current compute hardware."""
    cuda_avail = torch.cuda.is_available()
    if cuda_avail:
        dev_name = torch.cuda.get_device_name(0)
        cuda_ver = torch.version.cuda
        dev_count = torch.cuda.device_count()
        total_mem = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
        dev_type = "cuda"
    else:
        dev_name = "CPU"
        cuda_ver = None
        dev_count = 0
        total_mem = None
        dev_type = "cpu"

    return DeviceInfo(
        device_type=dev_type,
        device_name=dev_name,
        cuda_available=cuda_avail,
        cuda_version=cuda_ver,
        device_count=dev_count,
        memory_total_mb=total_mem,
    )
