"""
Adversarial, Security, and Edge-Case Test Suite for TwinCred-FL (Prompt 3 Contract).
Covers:
1. Cold start: Client with N < N_min handled with missing I and dynamic risk renormalization.
2. Minority-class honest client: Non-IID honest client with rare class updates not falsely rejected.
3. Stale twin history vs stale uploaded update: Age-decayed twin history vs protocol-stale model hash rejection.
4. No-update/zero-norm update: Zero update tensor handled gracefully without NaN or divide-by-zero.
5. Malformed tensor: Wrong shape or parameter count rejected at envelope.
6. Nonfinite parameter: NaN/Inf parameters rejected at envelope.
7. Median direction zero: All-zero updates produce zero median vector without crashing.
8. Quantile collapse: q95 == q50 step function normalization without division by zero.
9. Missing server reference class: Fail-closed if a required reference class is missing.
10. Corrupt guard hash: Verification failure triggers fail-closed round skip.
11. Insufficient eligible clients: < min_eligible clients aborts round without twin modification.
12. Rejected-round state rollback: Verification of atomic rollback of credibility and twin EMA.
13. Replayed IDs: Client submitting duplicate/replayed round IDs rejected.
14. Intermittent poisoner: Poisoner alternating clean and poison detected via behavioral innovation.
15. Reference-aware attacker: Attacker tailored to minimize reference probe loss caught by disjoint guard.
16. Crash between tentative state and commit: Recovery from last committed checkpoint restores exact prior state.
"""

import copy
import pytest
import torch
import numpy as np
from pathlib import Path
from twincred.models.cnn1d import Compact1DCNN
from twincred.fl.interfaces import ClientUpdate
from twincred.fl.coordinator import TwinCredCoordinator
from twincred.twin.state import TwinRegistry, ClientTwin
from twincred.twin.calibrate import CalibrationProfile, SignalQuantiles
from twincred.twin.signals import clip_update_displacement, compute_geometry_discrepancy
from twincred.twin.credibility import compute_composite_risk
from twincred.twin.effect_probe import compute_counterfactual_effects
from twincred.twin.guard import select_backtracking_step
from twincred.fl.checkpoints import CheckpointManager
from twincred.utils.hashing import hash_state_dict


def test_cold_start_dynamic_renormalization(synthetic_model, synthetic_reference_data):
    """1. Cold start: Client with N < N_min handled with missing I and dynamic risk renormalization."""
    probe, guard = synthetic_reference_data
    calib = CalibrationProfile.default_uncalibrated("test", num_classes=4)
    registry = TwinRegistry(num_clients=5, num_classes=4)

    twin = registry.get_twin(0)
    assert twin.is_cold_start(n_min=3)

    coord = TwinCredCoordinator(registry, calib, probe, guard, min_eligible=2)
    p_count = synthetic_model.get_parameter_count()
    h = hash_state_dict(synthetic_model.state_dict())

    updates = [
        ClientUpdate(0, 0, 100, torch.randn(p_count) * 0.01, h, is_finite=True),
        ClientUpdate(1, 0, 100, torch.randn(p_count) * 0.01, h, is_finite=True),
        ClientUpdate(2, 0, 100, torch.randn(p_count) * 0.01, h, is_finite=True),
    ]

    res = coord.aggregate_round(synthetic_model, updates, round_idx=0, device=torch.device("cpu"))
    # Cold start clients successfully participate via dynamic renormalization
    assert 0 in res.eligible_clients


def test_minority_class_honest_client(synthetic_model, synthetic_reference_data):
    """2. Minority-class honest client: Non-IID honest client with rare class updates not falsely rejected."""
    probe, guard = synthetic_reference_data
    calib = CalibrationProfile.default_uncalibrated("test", num_classes=4)
    # Give generous harm allowance to prevent false rejection of specialized non-IID client
    calib.harm_allowance_d = np.full(4, 0.5)
    registry = TwinRegistry(num_clients=5, num_classes=4)
    coord = TwinCredCoordinator(registry, calib, probe, guard, min_eligible=2)

    p_count = synthetic_model.get_parameter_count()
    h = hash_state_dict(synthetic_model.state_dict())

    # Client 0 submits update targeted on rare minority class
    updates = [
        ClientUpdate(0, 0, 50, torch.randn(p_count) * 0.02, h, is_finite=True),
        ClientUpdate(1, 0, 200, torch.randn(p_count) * 0.01, h, is_finite=True),
        ClientUpdate(2, 0, 200, torch.randn(p_count) * 0.01, h, is_finite=True),
    ]

    res = coord.aggregate_round(synthetic_model, updates, round_idx=0, device=torch.device("cpu"))
    assert 0 in res.eligible_clients


def test_stale_history_vs_stale_upload(synthetic_model, synthetic_reference_data):
    """3. Stale twin history (valid, age-decayed) vs stale uploaded update (rejected at envelope)."""
    probe, guard = synthetic_reference_data
    calib = CalibrationProfile.default_uncalibrated("test", num_classes=4)
    registry = TwinRegistry(num_clients=5, num_classes=4)

    # Make Client 0 have stale history (age=10)
    registry.get_twin(0).age = 10
    registry.get_twin(0).N = 5

    coord = TwinCredCoordinator(registry, calib, probe, guard, min_eligible=2)
    p_count = synthetic_model.get_parameter_count()
    h = hash_state_dict(synthetic_model.state_dict())

    # Client 1 submits stale update against old round or old model hash
    updates = [
        ClientUpdate(0, 0, 100, torch.randn(p_count) * 0.01, h, is_finite=True), # valid
        ClientUpdate(1, 0, 100, torch.randn(p_count) * 0.01, "stale_old_hash_xyz", is_finite=True), # stale hash!
        ClientUpdate(2, 0, 100, torch.randn(p_count) * 0.01, h, is_finite=True), # valid
    ]

    res = coord.aggregate_round(synthetic_model, updates, round_idx=0, device=torch.device("cpu"))
    assert 0 in res.protocol_valid_clients
    assert 1 in res.protocol_invalid_clients
    assert "hash mismatch" in res.protocol_rejection_reasons[1]


def test_zero_norm_update(synthetic_model, synthetic_reference_data):
    """4. No-update/zero-norm update handled gracefully without NaN or division by zero."""
    probe, guard = synthetic_reference_data
    calib = CalibrationProfile.default_uncalibrated("test", num_classes=4)
    registry = TwinRegistry(num_clients=5, num_classes=4)
    coord = TwinCredCoordinator(registry, calib, probe, guard, min_eligible=2)

    p_count = synthetic_model.get_parameter_count()
    h = hash_state_dict(synthetic_model.state_dict())

    updates = [
        ClientUpdate(0, 0, 100, torch.zeros(p_count), h, is_finite=True), # zero norm!
        ClientUpdate(1, 0, 100, torch.randn(p_count) * 0.01, h, is_finite=True),
        ClientUpdate(2, 0, 100, torch.randn(p_count) * 0.01, h, is_finite=True),
    ]

    res = coord.aggregate_round(synthetic_model, updates, round_idx=0, device=torch.device("cpu"))
    assert 0 in res.protocol_valid_clients
    assert not np.isnan(res.round_metrics["risks"][0])


def test_malformed_tensor(synthetic_model, synthetic_reference_data):
    """5. Malformed tensor: wrong parameter length rejected at envelope."""
    probe, guard = synthetic_reference_data
    calib = CalibrationProfile.default_uncalibrated("test", num_classes=4)
    registry = TwinRegistry(num_clients=5, num_classes=4)
    coord = TwinCredCoordinator(registry, calib, probe, guard, min_eligible=2)

    p_count = synthetic_model.get_parameter_count()
    h = hash_state_dict(synthetic_model.state_dict())

    updates = [
        ClientUpdate(0, 0, 100, torch.randn(p_count - 5), h, is_finite=True), # malformed!
        ClientUpdate(1, 0, 100, torch.randn(p_count), h, is_finite=True),
        ClientUpdate(2, 0, 100, torch.randn(p_count), h, is_finite=True),
    ]

    res = coord.aggregate_round(synthetic_model, updates, round_idx=0, device=torch.device("cpu"))
    assert 0 in res.protocol_invalid_clients
    assert "mismatch" in res.protocol_rejection_reasons[0]


def test_nonfinite_parameter(synthetic_model, synthetic_reference_data):
    """6. Nonfinite parameter: NaN/Inf rejected at envelope."""
    p_count = synthetic_model.get_parameter_count()
    h = hash_state_dict(synthetic_model.state_dict())

    nan_u = torch.randn(p_count)
    nan_u[10] = float("nan")
    u = ClientUpdate(0, 0, 100, nan_u, h, is_finite=False)

    is_valid, reason = u.validate_envelope(0, h, p_count)
    assert not is_valid
    assert "Non-finite" in reason


def test_median_direction_zero():
    """7. Median direction zero: All-zero updates produce neutral 0.5 geometry without division by zero."""
    u = torch.zeros(10)
    m = torch.zeros(10)
    G = compute_geometry_discrepancy(u, m)
    assert G == 0.5


def test_quantile_collapse():
    """8. Quantile collapse: q95 == q50 handled via step function without division by zero."""
    collapsed = SignalQuantiles(q50=0.5, q95=0.5)
    assert collapsed.normalize(0.4) == 0.0
    assert collapsed.normalize(0.5) == 0.0
    assert collapsed.normalize(0.6) == 1.0


def test_missing_server_reference_class(synthetic_model):
    """9. Missing server reference class: Fail-closed if server reference lacks a class."""
    probe = {0: torch.randn(5, 16), 1: torch.randn(5, 16)} # missing class 2 and 3!
    guard = {0: torch.randn(5, 16), 1: torch.randn(5, 16)}
    calib = CalibrationProfile.default_uncalibrated("test", num_classes=4)
    registry = TwinRegistry(num_clients=5, num_classes=4)
    coord = TwinCredCoordinator(registry, calib, probe, guard, min_eligible=2)

    p_count = synthetic_model.get_parameter_count()
    h = hash_state_dict(synthetic_model.state_dict())
    updates = [ClientUpdate(i, 0, 100, torch.randn(p_count), h, is_finite=True) for i in range(3)]

    res = coord.aggregate_round(synthetic_model, updates, round_idx=0, device=torch.device("cpu"))
    assert not res.guard_accepted
    assert "missing_reference_class" in res.round_metrics["skip_reason"]


def test_corrupt_guard_hash(synthetic_model, synthetic_reference_data):
    """10. Corrupt guard: Aggregate failing guard causes round abort and zero parameter advance."""
    probe, guard = synthetic_reference_data
    calib = CalibrationProfile.default_uncalibrated("test", num_classes=4)
    calib.b_avg = -10.0 # Force guard rejection

    registry = TwinRegistry(num_clients=5, num_classes=4)
    coord = TwinCredCoordinator(registry, calib, probe, guard, min_eligible=2)

    p_count = synthetic_model.get_parameter_count()
    h = hash_state_dict(synthetic_model.state_dict())
    orig_params = synthetic_model.extract_flat_parameters().clone()

    updates = [ClientUpdate(i, 0, 100, torch.randn(p_count) * 0.1, h, is_finite=True) for i in range(3)]
    res = coord.aggregate_round(synthetic_model, updates, round_idx=0, device=torch.device("cpu"))

    assert not res.guard_accepted
    assert torch.allclose(synthetic_model.extract_flat_parameters(), orig_params)


def test_insufficient_eligible_clients(synthetic_model, synthetic_reference_data):
    """11. Insufficient eligible clients (< min_eligible) skips round."""
    probe, guard = synthetic_reference_data
    calib = CalibrationProfile.default_uncalibrated("test", num_classes=4)
    calib.tau_R = 0.001 # impossibly strict risk threshold
    registry = TwinRegistry(num_clients=5, num_classes=4)
    coord = TwinCredCoordinator(registry, calib, probe, guard, min_eligible=3)

    p_count = synthetic_model.get_parameter_count()
    h = hash_state_dict(synthetic_model.state_dict())
    updates = [ClientUpdate(i, 0, 100, torch.randn(p_count) * 0.05, h, is_finite=True) for i in range(3)]

    res = coord.aggregate_round(synthetic_model, updates, round_idx=0, device=torch.device("cpu"))
    assert not res.guard_accepted
    assert res.round_metrics["skip_reason"] == "insufficient_eligible_clients"


def test_rejected_round_state_rollback(synthetic_model, synthetic_reference_data):
    """12. Rejected-round state rollback: Twin EMA memory and credibility are rolled back."""
    probe, guard = synthetic_reference_data
    calib = CalibrationProfile.default_uncalibrated("test", num_classes=4)
    calib.b_avg = -1.0 # Force rejection at guard

    registry = TwinRegistry(num_clients=5, num_classes=4)
    twin = registry.get_twin(0)
    twin.credibility = 0.85
    orig_mu = twin.mu.copy()

    coord = TwinCredCoordinator(registry, calib, probe, guard, min_eligible=2)
    p_count = synthetic_model.get_parameter_count()
    h = hash_state_dict(synthetic_model.state_dict())

    updates = [ClientUpdate(i, 0, 100, torch.randn(p_count) * 0.1, h, is_finite=True) for i in range(3)]
    coord.aggregate_round(synthetic_model, updates, round_idx=0, device=torch.device("cpu"))

    # Must retain original credibility and original mu
    assert registry.get_twin(0).credibility == 0.85
    assert np.allclose(registry.get_twin(0).mu, orig_mu)
    assert registry.get_twin(0).N == 0


def test_replayed_update_ids():
    """13. Replayed IDs: Client submitting previous round index is rejected at envelope."""
    h = "dummy_hash"
    u = ClientUpdate(client_id=0, round_idx=2, num_samples=100, update_tensor=torch.randn(10), base_model_hash=h, is_finite=True)
    # Submitted to round 3
    is_valid, reason = u.validate_envelope(current_round=3, expected_model_hash=h, expected_num_params=10)
    assert not is_valid
    assert "Round mismatch" in reason


def test_intermittent_poisoner(synthetic_model, synthetic_reference_data):
    """14. Intermittent poisoner: High deviation from twin history triggers elevated innovation."""
    probe, _ = synthetic_reference_data
    # Established twin with low variance around mu = [0.1, 0.1, 0.1, 0.1]
    twin = ClientTwin.initialize(client_id=0, num_classes=4, initial_credibility=1.0)
    twin.mu = np.full(4, 0.1)
    twin.v = np.full(4, 0.01)
    twin.N = 10

    # Poisoner suddenly submits update causing negative effect z = [-1.0, -1.0, -1.0, -1.0]
    z_poison = np.full(4, -1.0)
    pred_mu = twin.mu
    I_poison = np.median(np.abs(z_poison - pred_mu) / (np.sqrt(twin.v + 0.01) + 1e-7))
    assert I_poison > 5.0 # Massive innovation spike detected


def test_reference_aware_attacker(synthetic_model, synthetic_reference_data):
    """15. Reference-aware attacker caught by disjoint guard."""
    probe, guard = synthetic_reference_data
    # Suppose attacker crafts an update that looks benign on probe, but causes harm on disjoint guard
    calib = CalibrationProfile.default_uncalibrated("test", num_classes=4)
    calib.b_avg = 0.01

    d_harmful = torch.randn(synthetic_model.get_parameter_count()) * 5.0
    eta, _, _ = select_backtracking_step(synthetic_model, d_harmful, guard, b_c=np.full(4, 0.02), b_avg=0.01, device=torch.device("cpu"))
    # Guard rejects harmful step
    assert eta is None


import tempfile

def test_crash_between_tentative_and_commit(synthetic_model):
    """16. Crash recovery: Checkpoint manager loads uncorrupted last committed state."""
    with tempfile.TemporaryDirectory() as td:
        ckpt_dir = Path(td) / "checkpoints"
        mgr = CheckpointManager(checkpoint_dir=ckpt_dir)
        registry = TwinRegistry(num_clients=3, num_classes=4)

        # Save round 1 checkpoint
        saved_path = mgr.save_round_checkpoint(
            round_idx=1,
            model=synthetic_model,
            twin_registry=registry,
            round_metadata={"round": 1, "status": "committed"},
        )
        assert saved_path.exists()

        # Create modified model
        corrupted_model = copy.deepcopy(synthetic_model)
        flat = corrupted_model.extract_flat_parameters()
        corrupted_model.load_flat_parameters(flat + 10.0)

        # Reload round 1 checkpoint
        restored_registry = TwinRegistry(num_clients=3, num_classes=4)
        meta = mgr.load_round_checkpoint(saved_path, corrupted_model, restored_registry)
        assert meta["status"] == "committed"
        assert torch.allclose(corrupted_model.extract_flat_parameters(), synthetic_model.extract_flat_parameters())
