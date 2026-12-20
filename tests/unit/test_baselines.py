"""
Unit tests for the four locked external baseline comparators:
1. FedAvg (McMahan et al., 2017)
2. Coordinatewise Trimmed Mean (Yin et al., 2018)
3. TrustFed-IDS (Sankeawthong et al., 2026 - adapted)
4. FL-TWIN (Hamwi & Mittal, 2026 - adapted)
"""

import math
import numpy as np
import pytest
import torch
from twincred.baselines.fedavg import FedAvg
from twincred.baselines.trimmed_mean import CoordinatewiseTrimmedMean
from twincred.baselines.trustfed_ids import TrustFedIDS
from twincred.baselines.fl_twin import FLTwin
from twincred.fl.interfaces import ClientUpdate
from twincred.models.cnn1d import Compact1DCNN


def make_dummy_update(
    client_id: int,
    tensor_vals: list,
    samples: int = 100,
    round_idx: int = 0,
    base_hash: str = "hash",
    is_finite: bool = True,
    train_loss: float = 0.5,
) -> ClientUpdate:
    t = torch.tensor(tensor_vals, dtype=torch.float32)
    return ClientUpdate(
        client_id=client_id,
        round_idx=round_idx,
        num_samples=samples,
        update_tensor=t,
        base_model_hash=base_hash,
        is_finite=is_finite,
        train_loss=train_loss,
    )


def test_fedavg_uniform_aggregation():
    updates = [
        make_dummy_update(0, [1.0, 2.0], samples=100),
        make_dummy_update(1, [3.0, 4.0], samples=100),
    ]
    fedavg = FedAvg()
    agg = fedavg.aggregate_updates(updates, num_classes=2, device=torch.device("cpu"))
    assert torch.allclose(agg, torch.tensor([2.0, 3.0]))


def test_fedavg_weighted_aggregation():
    # Client 0: weight 0.75, Client 1: weight 0.25
    updates = [
        make_dummy_update(0, [2.0, 2.0], samples=300),
        make_dummy_update(1, [6.0, 10.0], samples=100),
    ]
    fedavg = FedAvg()
    agg = fedavg.aggregate_updates(updates, num_classes=2, device=torch.device("cpu"))
    # Expected: 0.75 * 2.0 + 0.25 * 6.0 = 1.5 + 1.5 = 3.0
    # Expected: 0.75 * 2.0 + 0.25 * 10.0 = 1.5 + 2.5 = 4.0
    assert torch.allclose(agg, torch.tensor([3.0, 4.0]))


def test_trimmed_mean_small_m_untrimmed():
    """When m < 5, floor(0.20 * m) = 0: no trimming occurs (untrimmed mean)."""
    updates = [
        make_dummy_update(0, [100.0]),  # outlier
        make_dummy_update(1, [1.0]),
        make_dummy_update(2, [2.0]),
    ]
    tm = CoordinatewiseTrimmedMean(trim_fraction=0.20)
    agg = tm.aggregate_updates(updates, num_classes=1, device=torch.device("cpu"))
    assert np.isclose(agg.item(), 103.0 / 3.0)


def test_trimmed_mean_large_m_trims():
    """When m = 5, floor(0.20 * 5) = 1: removes lowest and highest."""
    vals = [0.0, 1.0, 2.0, 3.0, 100.0]
    updates = [make_dummy_update(i, [v]) for i, v in enumerate(vals)]
    tm = CoordinatewiseTrimmedMean(trim_fraction=0.20)
    agg = tm.aggregate_updates(updates, num_classes=1, device=torch.device("cpu"))
    assert np.isclose(agg.item(), 2.0)


def test_trimmed_mean_coordinatewise_independence():
    """Different coordinates can be trimmed from different clients."""
    # 5 clients, 2 coordinates
    # Coord 0: [0, 1, 2, 3, 100] -> trims 0 and 100 -> mean(1, 2, 3) = 2.0
    # Coord 1: [100, 10, 20, 30, 0] -> trims 0 and 100 -> mean(10, 20, 30) = 20.0
    updates = [
        make_dummy_update(0, [0.0, 100.0]),
        make_dummy_update(1, [1.0, 10.0]),
        make_dummy_update(2, [2.0, 20.0]),
        make_dummy_update(3, [3.0, 30.0]),
        make_dummy_update(4, [100.0, 0.0]),
    ]
    tm = CoordinatewiseTrimmedMean(trim_fraction=0.20)
    agg = tm.aggregate_updates(updates, num_classes=1, device=torch.device("cpu"))
    assert torch.allclose(agg, torch.tensor([2.0, 20.0]))


def test_trustfed_ids_downweights_adversary():
    # Honest clients agree on positive direction, adversary sends opposite
    updates = [
        make_dummy_update(0, [1.0, 1.0], train_loss=0.1),
        make_dummy_update(1, [1.1, 0.9], train_loss=0.1),
        make_dummy_update(2, [0.9, 1.1], train_loss=0.1),
        make_dummy_update(3, [-10.0, -10.0], train_loss=5.0),  # adversary
    ]
    baseline = TrustFedIDS(num_clients=4, trust_threshold=0.3)
    agg = baseline.aggregate_updates(updates, num_classes=2, device=torch.device("cpu"))
    # Aggregated vector must remain positive, rejecting or downweighting adversary
    assert agg[0].item() > 0.0
    assert agg[1].item() > 0.0


def test_fl_twin_norm_screening():
    # 5 clients: 4 normal, 1 extreme outlier norm
    updates = [
        make_dummy_update(0, [1.0, 1.0]),
        make_dummy_update(1, [1.1, 0.9]),
        make_dummy_update(2, [0.9, 1.1]),
        make_dummy_update(3, [1.0, 1.0]),
        make_dummy_update(4, [1000.0, 1000.0]),  # extreme norm
    ]
    baseline = FLTwin(num_clients=5, norm_tolerance_factor=2.0)
    agg = baseline.aggregate_updates(updates, num_classes=2, device=torch.device("cpu"))
    # Outlier must be screened out by Layer 1 norm check
    assert torch.norm(agg, p=2).item() < 10.0


def test_baseline_aggregate_round_fail_closed():
    """All baselines must reject protocol-invalid updates fail-closed."""
    model = Compact1DCNN(num_features=16, num_classes=2)
    current_hash = "correct_hash"
    
    # Intentionally corrupt update with wrong hash
    bad_update = ClientUpdate(
        client_id=0,
        round_idx=0,
        num_samples=100,
        update_tensor=torch.randn(model.get_parameter_count()),
        base_model_hash="wrong_hash",
        is_finite=True,
    )
    
    fedavg = FedAvg()
    result = fedavg.aggregate_round(
        global_model=model,
        client_updates=[bad_update],
        round_idx=0,
        device=torch.device("cpu"),
    )
    assert len(result.protocol_valid_clients) == 0
    assert len(result.protocol_invalid_clients) == 1
    assert result.guard_accepted is False
