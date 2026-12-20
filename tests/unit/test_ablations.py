"""
Unit tests for internal mechanism ablations A1-A10:
A1: No historical twin innovation (neutral prior)
A2: Equal accepted-client weights (uniform weighting over eligible clients)
A3: No aggregate guard (always commits with eta=1.0)
A4: Frozen-history twin after warm-up (effects EMA frozen after N_min updates)
A5: Reference-size variation (sensitivity to reference sample size)
A6: No class balancing in probes (unbalanced probe sampling)
A7: Median-only innovation vs sparse-plus-tail innovation
A8: Ordinary EMA vs clipped-residual robust EMA
A9: Loss-effect-only vs loss-effect plus directional conflict
A10: Fixed heuristic threshold vs clean-development calibrated threshold
"""

import numpy as np
import pytest
import torch
from twincred.fl.coordinator import TwinCredCoordinator
from twincred.fl.interfaces import ClientUpdate
from twincred.models.cnn1d import Compact1DCNN
from twincred.twin.calibrate import CalibrationProfile
from twincred.twin.state import TwinRegistry
from twincred.utils.hashing import hash_state_dict


def setup_coordinator_and_updates(
    num_clients: int = 4,
    num_features: int = 16,
    num_classes: int = 2,
    **coordinator_kwargs,
):
    torch.manual_seed(42)
    model = Compact1DCNN(num_features=num_features, num_classes=num_classes)
    registry = TwinRegistry(num_clients=num_clients, num_classes=num_classes)
    calib = CalibrationProfile.default_uncalibrated("ablation_test", num_classes=num_classes)

    ref_probe = {c: torch.randn(10, num_features) for c in range(num_classes)}
    ref_guard = {c: torch.randn(10, num_features) for c in range(num_classes)}

    coord = TwinCredCoordinator(
        twin_registry=registry,
        calibration=calib,
        reference_probe=ref_probe,
        reference_guard=ref_guard,
        min_eligible=2,
        **coordinator_kwargs,
    )

    expected_hash = hash_state_dict(model.state_dict())
    updates = [
        ClientUpdate(
            client_id=i,
            round_idx=0,
            num_samples=100 * (i + 1),
            update_tensor=torch.randn(model.get_parameter_count()) * 0.01,
            base_model_hash=expected_hash,
            is_finite=True,
        )
        for i in range(num_clients)
    ]
    return coord, model, updates


def test_ablation_a1_neutral_prior():
    """A1: Uses neutral prior instead of historical twin prediction."""
    coord, model, updates = setup_coordinator_and_updates(neutral_prior=True)
    res = coord.aggregate_round(model, updates, round_idx=0, device=torch.device("cpu"))
    assert res.guard_accepted is True
    assert coord.neutral_prior is True


def test_ablation_a2_equal_weights():
    """A2: Replaces credibility weighting with equal weights 1/|V_t|."""
    coord, model, updates = setup_coordinator_and_updates(equal_weights=True)
    res = coord.aggregate_round(model, updates, round_idx=0, device=torch.device("cpu"))
    assert res.guard_accepted is True
    weights = res.round_metrics["weights"]
    eligible_count = len(res.eligible_clients)
    expected_weight = 1.0 / eligible_count
    for cid in res.eligible_clients:
        assert np.isclose(weights[cid], expected_weight)


def test_ablation_a3_disable_guard():
    """A3: Commits directly with eta=1.0 without guard line search."""
    coord, model, updates = setup_coordinator_and_updates(disable_guard=True)
    res = coord.aggregate_round(model, updates, round_idx=0, device=torch.device("cpu"))
    assert res.guard_accepted is True
    assert res.selected_eta == 1.0
    assert "ablation_A3_disabled_guard" in res.round_metrics["guard_audit"]


def test_ablation_a4_frozen_history():
    """A4: Freezes twin history (mu, v) once warm-up is reached."""
    coord, model, updates = setup_coordinator_and_updates(frozen_history=True)
    # Warm up client 0 by manually updating observation count past N_min
    twin0 = coord.registry.get_twin(0)
    twin0.N = 5  # Warm-up completed
    frozen_mu = twin0.mu.copy()
    frozen_v = twin0.v.copy()

    # Run round
    res = coord.aggregate_round(model, updates, round_idx=0, device=torch.device("cpu"))
    assert res.guard_accepted is True
    # Twin 0's mu and v must remain unchanged because history is frozen
    assert np.allclose(twin0.mu, frozen_mu)
    assert np.allclose(twin0.v, frozen_v)


def test_ablation_a5_reference_size_variation():
    """A5: Tests sensitivity to reference size (varying probe/guard sample count)."""
    num_features = 16
    num_classes = 2
    for ref_size in [4, 16, 64]:
        ref_probe = {c: torch.randn(ref_size, num_features) for c in range(num_classes)}
        ref_guard = {c: torch.randn(ref_size, num_features) for c in range(num_classes)}
        model = Compact1DCNN(num_features=num_features, num_classes=num_classes)
        registry = TwinRegistry(num_clients=3, num_classes=num_classes)
        calib = CalibrationProfile.default_uncalibrated("a5", num_classes=num_classes)
        coord = TwinCredCoordinator(
            twin_registry=registry,
            calibration=calib,
            reference_probe=ref_probe,
            reference_guard=ref_guard,
            min_eligible=2,
        )
        expected_hash = hash_state_dict(model.state_dict())
        updates = [
            ClientUpdate(
                client_id=i,
                round_idx=0,
                num_samples=50,
                update_tensor=torch.randn(model.get_parameter_count()) * 0.01,
                base_model_hash=expected_hash,
                is_finite=True,
            )
            for i in range(3)
        ]
        res = coord.aggregate_round(model, updates, round_idx=0, device=torch.device("cpu"))
        assert res.guard_accepted is True


def test_ablation_a6_unbalanced_probes():
    """A6: Evaluates when probe reference has unbalanced class representations."""
    num_features = 16
    num_classes = 2
    # Extreme imbalance in probe: 100 samples for class 0, 5 samples for class 1
    ref_probe = {0: torch.randn(100, num_features), 1: torch.randn(5, num_features)}
    ref_guard = {0: torch.randn(20, num_features), 1: torch.randn(20, num_features)}
    model = Compact1DCNN(num_features=num_features, num_classes=num_classes)
    registry = TwinRegistry(num_clients=3, num_classes=num_classes)
    calib = CalibrationProfile.default_uncalibrated("a6", num_classes=num_classes)
    coord = TwinCredCoordinator(
        twin_registry=registry,
        calibration=calib,
        reference_probe=ref_probe,
        reference_guard=ref_guard,
        min_eligible=2,
    )
    expected_hash = hash_state_dict(model.state_dict())
    updates = [
        ClientUpdate(
            client_id=i,
            round_idx=0,
            num_samples=50,
            update_tensor=torch.randn(model.get_parameter_count()) * 0.01,
            base_model_hash=expected_hash,
            is_finite=True,
        )
        for i in range(3)
    ]
    res = coord.aggregate_round(model, updates, round_idx=0, device=torch.device("cpu"))
    assert res.guard_accepted is True


def test_ablation_a7_median_only_innovation():
    """A7: Uses median-only innovation instead of sparse-plus-tail."""
    coord, model, updates = setup_coordinator_and_updates(median_only_innovation=True)
    res = coord.aggregate_round(model, updates, round_idx=0, device=torch.device("cpu"))
    assert res.guard_accepted is True
    assert coord.median_only_innovation is True


def test_ablation_a8_unclipped_ema():
    """A8: Uses ordinary unclipped EMA instead of clipped-residual robust EMA."""
    coord, model, updates = setup_coordinator_and_updates(unclipped_ema=True)
    res = coord.aggregate_round(model, updates, round_idx=0, device=torch.device("cpu"))
    assert res.guard_accepted is True
    assert coord.unclipped_ema is True


def test_ablation_a9_disable_directional_conflict():
    """A9: Disables directional conflict projection from harm calculation."""
    coord, model, updates = setup_coordinator_and_updates(disable_directional_conflict=True)
    res = coord.aggregate_round(model, updates, round_idx=0, device=torch.device("cpu"))
    assert res.guard_accepted is True
    assert coord.disable_directional_conflict is True


def test_ablation_a10_heuristic_thresholds():
    """A10: Uses fixed heuristic thresholds (0.60, 0.50) instead of calibrated."""
    coord, model, updates = setup_coordinator_and_updates(use_heuristic_thresholds=True)
    res = coord.aggregate_round(model, updates, round_idx=0, device=torch.device("cpu"))
    assert res.guard_accepted is True
    assert coord.use_heuristic_thresholds is True
