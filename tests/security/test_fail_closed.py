"""
Security and integrity tests for fail-closed behavior.
Verifies that:
- Non-finite updates (NaN/Inf) are rejected before aggregation.
- Insufficient eligible clients (< min_eligible) abort the round without committing.
- Guard rejection triggers complete rollback of tentative twin states and model weights.
"""

import copy
import pytest
import torch
import numpy as np
from twincred.models.cnn1d import Compact1DCNN
from twincred.fl.interfaces import ClientUpdate
from twincred.fl.coordinator import TwinCredCoordinator
from twincred.twin.state import TwinRegistry
from twincred.twin.calibrate import CalibrationProfile
from twincred.utils.hashing import hash_state_dict


def test_fail_closed_on_insufficient_valid_updates(synthetic_model, synthetic_reference_data):
    probe, guard = synthetic_reference_data
    calib = CalibrationProfile.default_uncalibrated("test", num_classes=4)
    registry = TwinRegistry(num_clients=5, num_classes=4)
    coord = TwinCredCoordinator(registry, calib, probe, guard, min_eligible=3)

    p_count = synthetic_model.get_parameter_count()
    h = hash_state_dict(synthetic_model.state_dict())

    # Only 2 valid updates, 2 non-finite (NaN/Inf)
    updates = [
        ClientUpdate(0, 0, 100, torch.randn(p_count), h, is_finite=True),
        ClientUpdate(1, 0, 100, torch.randn(p_count), h, is_finite=True),
        ClientUpdate(2, 0, 100, torch.full((p_count,), float("nan")), h, is_finite=False),
        ClientUpdate(3, 0, 100, torch.full((p_count,), float("inf")), h, is_finite=False),
    ]

    res = coord.aggregate_round(synthetic_model, updates, round_idx=0, device=torch.device("cpu"))
    assert not res.guard_accepted
    assert res.round_metrics.get("skip_reason") == "insufficient_protocol_valid_clients"


def test_guard_rejection_triggers_twin_rollback(synthetic_model, synthetic_reference_data):
    probe, guard = synthetic_reference_data
    # Set impossible guard tolerance to force rejection
    calib = CalibrationProfile.default_uncalibrated("test", num_classes=4)
    calib.b_avg = -100.0 # Guaranteed failure

    registry = TwinRegistry(num_clients=5, num_classes=4)
    coord = TwinCredCoordinator(registry, calib, probe, guard, min_eligible=2)

    p_count = synthetic_model.get_parameter_count()
    h = hash_state_dict(synthetic_model.state_dict())
    orig_params = synthetic_model.extract_flat_parameters().clone()
    orig_twin0_cred = registry.get_twin(0).credibility

    updates = [
        ClientUpdate(0, 0, 100, torch.randn(p_count) * 0.1, h, is_finite=True),
        ClientUpdate(1, 0, 100, torch.randn(p_count) * 0.1, h, is_finite=True),
        ClientUpdate(2, 0, 100, torch.randn(p_count) * 0.1, h, is_finite=True),
    ]

    res = coord.aggregate_round(synthetic_model, updates, round_idx=0, device=torch.device("cpu"))
    assert not res.guard_accepted
    # Model parameters must be UNMODIFIED
    assert torch.allclose(synthetic_model.extract_flat_parameters(), orig_params)
    # Twin credibility must NOT be modified
    assert registry.get_twin(0).credibility == orig_twin0_cred
    assert registry.get_twin(0).N == 0
