"""
Unit tests for IDS Model Architectures.
Verifies forward/backward pass, tensor shapes, parameter counts,
and strictly enforces NO BatchNorm layers exist in Compact1DCNN.
"""

import pytest
import torch
import torch.nn as nn
from twincred.models.cnn1d import Compact1DCNN
from twincred.models.mlp import BaselineMLP


def test_cnn1d_shapes_and_backward():
    """Verifies forward and backward pass for Compact1DCNN with 2D and 3D inputs."""
    batch_size = 16
    num_features = 46 # CICIoT2023 feature size
    num_classes = 8

    model = Compact1DCNN(num_features=num_features, num_classes=num_classes)

    # 2D input [batch, features]
    x_2d = torch.randn(batch_size, num_features)
    logits_2d = model(x_2d)
    assert logits_2d.shape == (batch_size, num_classes)

    # 3D input [batch, 1, features]
    x_3d = torch.randn(batch_size, 1, num_features)
    logits_3d = model(x_3d)
    assert logits_3d.shape == (batch_size, num_classes)

    # Backward pass
    target = torch.randint(0, num_classes, (batch_size,))
    loss = nn.CrossEntropyLoss()(logits_2d, target)
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Parameter {name} has no gradient!"


def test_strictly_no_batchnorm():
    """
    STRICT RESEARCH REQUIREMENT:
    Verify that Compact1DCNN does not contain any BatchNorm1d, BatchNorm2d, or SyncBatchNorm.
    """
    model = Compact1DCNN(num_features=46, num_classes=8)
    for module in model.modules():
        assert not isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)), \
            f"Found forbidden BatchNorm layer: {module}"


def test_flat_parameters_load_and_extract():
    """Verifies flat parameter serialization and roundtrip loading."""
    model = Compact1DCNN(num_features=16, num_classes=4)
    flat_params = model.extract_flat_parameters()
    assert flat_params.dim() == 1
    assert flat_params.numel() == model.get_parameter_count()

    # Modify flat parameters and reload
    new_flat = flat_params + 1.0
    model.load_flat_parameters(new_flat)
    reloaded_flat = model.extract_flat_parameters()
    assert torch.allclose(reloaded_flat, new_flat)
