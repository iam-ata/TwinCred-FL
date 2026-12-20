"""
Server reference loss and counterfactual probe effect computation
(Equations eq:class_loss_v3, eq:effect_v3, eq:directional_v3).
"""

from typing import Dict, List, Optional
import copy
import numpy as np
import torch
import torch.nn as nn
from twincred.models.base import BaseIDSModel


def compute_classwise_ref_loss(
    model: BaseIDSModel,
    reference_data: Dict[int, torch.Tensor],
    device: torch.device,
    min_support: int = 1,
) -> np.ndarray:
    """
    Computes class-stratified cross-entropy loss L_c(theta; R^s) (Equation eq:class_loss_v3).
    Fails closed if any class has fewer than min_support examples.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="mean")
    num_classes = model.num_classes
    losses = np.zeros(num_classes, dtype=np.float64)

    with torch.no_grad():
        for c in range(num_classes):
            if c not in reference_data or reference_data[c].shape[0] < min_support:
                raise ValueError(f"Reference data missing or under-supported for class {c}")
            x_c = reference_data[c].to(device)
            y_c = torch.full((x_c.shape[0],), c, dtype=torch.long, device=device)
            logits = model(x_c)
            loss_val = criterion(logits, y_c).item()
            losses[c] = loss_val

    return losses


def compute_classwise_gradients(
    model: BaseIDSModel,
    reference_data: Dict[int, torch.Tensor],
    device: torch.device,
) -> Dict[int, torch.Tensor]:
    """
    Computes classwise reference loss gradients g_t^c = nabla_theta L_c(theta_t; R^p).
    Computed ONCE per global checkpoint and reused across candidate client updates.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="mean")
    num_classes = model.num_classes
    grads = {}

    for c in range(num_classes):
        if c not in reference_data or reference_data[c].shape[0] == 0:
            continue
        model.zero_grad()
        x_c = reference_data[c].to(device)
        y_c = torch.full((x_c.shape[0],), c, dtype=torch.long, device=device)
        logits = model(x_c)
        loss = criterion(logits, y_c)
        loss.backward()

        # Extract flat gradient
        flat_grad_list = []
        for p in model.parameters():
            if p.grad is not None:
                flat_grad_list.append(p.grad.detach().flatten())
            else:
                flat_grad_list.append(torch.zeros_like(p.data).flatten())
        grads[c] = torch.cat(flat_grad_list).detach()
        model.zero_grad()

    return grads


def compute_counterfactual_effects(
    global_model: BaseIDSModel,
    clipped_update: torch.Tensor,
    reference_probe: Dict[int, torch.Tensor],
    scale_s: np.ndarray,
    device: torch.device,
    epsilon: float = 1e-7,
) -> np.ndarray:
    """
    Computes dimensionless classwise counterfactual effect vector z_{i,t}^c (Equation eq:effect_v3):
        z_{i,t}^c = ( L_c(theta_t; R^probe) - L_c(theta_{i,t}^cf; R^probe) ) / (s_c + epsilon)
    where theta_{i,t}^cf = theta_t + u_bar_{i,t}.
    Positive z^c indicates beneficial progress; negative z^c indicates deterioration.
    """
    # 1. Base loss with global model theta_t
    base_losses = compute_classwise_ref_loss(global_model, reference_probe, device)

    # 2. Counterfactual model theta_cf = theta_t + u_bar
    cf_model = copy.deepcopy(global_model)
    cf_model.eval()
    flat_params = cf_model.extract_flat_parameters()
    cf_model.load_flat_parameters(flat_params + clipped_update.to(flat_params.device))

    # 3. Counterfactual loss
    cf_losses = compute_classwise_ref_loss(cf_model, reference_probe, device)

    # 4. Dimensionless effect z^c
    z_effects = (base_losses - cf_losses) / (scale_s + epsilon)
    return z_effects
