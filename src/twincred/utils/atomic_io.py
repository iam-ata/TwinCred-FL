"""
Atomic I/O utilities for TwinCred-FL.
Prevents file corruption upon abrupt interruption by writing to a temporary file
in the same filesystem volume before renaming it atomically.
"""

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict
import torch
import yaml


def atomic_write_text(file_path: Path, content: str, encoding: str = "utf-8") -> None:
    """Writes text to file_path atomically."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = file_path.parent
    with tempfile.NamedTemporaryFile("w", dir=temp_dir, delete=False, encoding=encoding) as tf:
        tf.write(content)
        temp_name = tf.name
    os.replace(temp_name, file_path)


def atomic_write_json(file_path: Path, data: Any, indent: int = 2) -> None:
    """Serializes data to JSON atomically."""
    content = json.dumps(data, indent=indent, sort_keys=True, default=str)
    atomic_write_text(file_path, content)


def atomic_write_yaml(file_path: Path, data: Any) -> None:
    """Serializes data to YAML atomically."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = file_path.parent
    with tempfile.NamedTemporaryFile("w", dir=temp_dir, delete=False, encoding="utf-8") as tf:
        yaml.safe_dump(data, tf, sort_keys=False)
        temp_name = tf.name
    os.replace(temp_name, file_path)


def atomic_save_torch(file_path: Path, obj: Any) -> None:
    """Saves a PyTorch object atomically."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    temp_dir = file_path.parent
    with tempfile.NamedTemporaryFile("wb", dir=temp_dir, delete=False) as tf:
        torch.save(obj, tf)
        temp_name = tf.name
    os.replace(temp_name, file_path)
