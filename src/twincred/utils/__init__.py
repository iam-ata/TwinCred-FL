"""Utilities module for TwinCred-FL."""

from twincred.utils.errors import (
    ErrorCode,
    TwinCredError,
    FailClosedError,
    IntegrityError,
    ProvenanceError,
)
from twincred.utils.logging import get_logger
from twincred.utils.device import get_device, get_device_info, DeviceInfo
from twincred.utils.seeding import seed_everything, derive_client_seed, LOCKED_SEEDS
from twincred.utils.hashing import hash_bytes, hash_file, hash_dict, hash_state_dict
from twincred.utils.atomic_io import (
    atomic_write_text,
    atomic_write_json,
    atomic_write_yaml,
    atomic_save_torch,
)

__all__ = [
    "ErrorCode",
    "TwinCredError",
    "FailClosedError",
    "IntegrityError",
    "ProvenanceError",
    "get_logger",
    "get_device",
    "get_device_info",
    "DeviceInfo",
    "seed_everything",
    "derive_client_seed",
    "LOCKED_SEEDS",
    "hash_bytes",
    "hash_file",
    "hash_dict",
    "hash_state_dict",
    "atomic_write_text",
    "atomic_write_json",
    "atomic_write_yaml",
    "atomic_save_torch",
]
