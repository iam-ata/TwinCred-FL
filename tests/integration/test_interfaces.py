"""
Integration test verifying shared interface across all five methods:
1. TwinCred-FL (proposed)
2. FedAvg
3. Trimmed Mean
4. TrustFed-IDS
5. FL-TWIN
"""

import pytest
import torch
from twincred.models.cnn1d import Compact1DCNN
from twincred.fl.interfaces import ClientUpdate, IFLMethod, RoundResult
from twincred.fl.coordinator import TwinCredCoordinator
from twincred.baselines.fedavg import FedAvg
from twincred.baselines.trimmed_mean import CoordinatewiseTrimmedMean
from twincred.baselines.trustfed_ids import TrustFedIDS
from twincred.baselines.fl_twin import FLTwin
from twincred.twin.state import TwinRegistry
from twincred.twin.calibrate import CalibrationProfile
from twincred.utils.hashing import hash_state_dict


def test_shared_method_interface(synthetic_model, synthetic_reference_data):
    probe, guard = synthetic_reference_data
    calib = CalibrationProfile.default_uncalibrated("test", num_classes=4)
    registry = TwinRegistry(num_clients=5, num_classes=4)

    methods: list[IFLMethod] = [
        TwinCredCoordinator(registry, calib, probe, guard, min_eligible=2),
        FedAvg(),
        CoordinatewiseTrimmedMean(),
        TrustFedIDS(num_clients=5),
        FLTwin(num_clients=5),
    ]

    p_count = synthetic_model.get_parameter_count()
    current_hash = hash_state_dict(synthetic_model.state_dict())

    updates = [
        ClientUpdate(
            client_id=i,
            round_idx=0,
            num_samples=100,
            update_tensor=torch.randn(p_count) * 0.01,
            base_model_hash=current_hash,
            is_finite=True,
            train_loss=0.5,
        )
        for i in range(5)
    ]

    for m in methods:
        res = m.aggregate_round(
            global_model=synthetic_model,
            client_updates=updates,
            round_idx=0,
            device=torch.device("cpu"),
        )
        assert isinstance(res, RoundResult)
        assert res.method_name == m.method_name
        assert len(res.selected_clients) == 5
        assert isinstance(res.round_duration_sec, float)
