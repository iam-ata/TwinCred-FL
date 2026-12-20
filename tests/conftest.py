"""
Pytest configuration and shared fixtures for TwinCred-FL tests.
"""

import sys
from pathlib import Path
import pytest
import torch
import numpy as np

# Ensure src/ is on sys.path
src_dir = Path(__file__).resolve().parent.parent / "src"
if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))

from twincred.models.cnn1d import Compact1DCNN
from twincred.twin.state import TwinRegistry
from twincred.twin.calibrate import CalibrationProfile


@pytest.fixture
def synthetic_model():
    """Provides a tiny Compact1DCNN model for unit testing."""
    torch.manual_seed(42)
    return Compact1DCNN(num_features=16, num_classes=4, dropout_rate=0.2)


@pytest.fixture
def synthetic_twin_registry():
    """Provides a fresh TwinRegistry for 10 clients and 4 classes."""
    return TwinRegistry(num_clients=10, num_classes=4, initial_credibility=1.0)


@pytest.fixture
def default_calibration():
    """Provides default calibration profile for 4 classes."""
    return CalibrationProfile.default_uncalibrated("synthetic_ids", num_classes=4)


@pytest.fixture
def synthetic_reference_data():
    """Generates synthetic probe and guard reference dictionaries."""
    torch.manual_seed(42)
    probe = {c: torch.randn(10, 16) for c in range(4)}
    guard = {c: torch.randn(10, 16) for c in range(4)}
    return probe, guard
