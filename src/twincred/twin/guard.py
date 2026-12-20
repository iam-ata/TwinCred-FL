"""
Aggregate candidate guard verification and backtracking line search
with simultaneous uncertainty awareness (Equations eq:guard_delta_v3, eq:guard_class_v3, eq:global_update_v3).
Evaluated on independent server-authorized GUARD reference set (disjoint from PROBE).
"""

from typing import Dict, List, Optional, Tuple
import copy
import math
import numpy as np
import torch
import torch.nn as nn
from twincred.models.base import BaseIDSModel
from twincred.twin.effect_probe import compute_classwise_ref_loss

GUARD_STEPS: List[float] = [1.0, 0.5, 0.25, 0.125]


def evaluate_guard_step_uncertainty(
    global_model: BaseIDSModel,
    aggregate_d_t: torch.Tensor,
    eta: float,
    reference_guard: Dict[int, torch.Tensor],
    base_guard_losses: np.ndarray,
    device: torch.device,
    z_alpha: float = 2.326, # 99% one-sided bound / multiplicity corrected
    min_guard_samples: int = 1,
) -> Tuple[np.ndarray, np.ndarray, float, float, bool]:
    """
    Computes classwise loss changes D_c(eta) and simultaneous upper confidence bounds UCB_c(eta)
    on guard reference data (Equations eq:guard_delta_v3, eq:guard_class_v3).

    Returns:
        (mean_diff, ucb_diff, mean_D_avg, ucb_D_avg, support_valid)
    """
    global_model.eval()
    cand_model = copy.deepcopy(global_model)
    cand_model.eval()
    flat_params = cand_model.extract_flat_parameters()
    step_displacement = (eta * aggregate_d_t).to(flat_params.device)
    cand_model.load_flat_parameters(flat_params + step_displacement)

    num_classes = global_model.num_classes
    criterion_none = nn.CrossEntropyLoss(reduction="none")

    mean_diff = np.zeros(num_classes, dtype=np.float64)
    ucb_diff = np.zeros(num_classes, dtype=np.float64)

    all_paired_diffs = []

    with torch.no_grad():
        for c in range(num_classes):
            if c not in reference_guard or reference_guard[c].shape[0] < min_guard_samples:
                # Missing or under-supported guard class -> fail-closed!
                return mean_diff, ucb_diff, 1e6, 1e6, False

            x_c = reference_guard[c].to(device)
            y_c = torch.full((x_c.shape[0],), c, dtype=torch.long, device=device)

            base_loss_per_ex = criterion_none(global_model(x_c), y_c).cpu().numpy()
            cand_loss_per_ex = criterion_none(cand_model(x_c), y_c).cpu().numpy()

            paired_d = cand_loss_per_ex - base_loss_per_ex
            all_paired_diffs.extend(paired_d.tolist())

            n_c = len(paired_d)
            mean_d = float(np.mean(paired_d))
            std_d = float(np.std(paired_d, ddof=1)) if n_c > 1 else 0.0
            se_d = std_d / math.sqrt(n_c) if n_c > 0 else 0.0

            # Simultaneous Upper Confidence Bound (Equation eq:guard_class_v3)
            ucb_c = mean_d + z_alpha * se_d

            mean_diff[c] = mean_d
            ucb_diff[c] = ucb_c

    macro_mean = float(np.mean(mean_diff))
    overall_se = float(np.std(all_paired_diffs, ddof=1) / math.sqrt(len(all_paired_diffs))) if len(all_paired_diffs) > 1 else 0.0
    macro_ucb = macro_mean + z_alpha * overall_se

    return mean_diff, ucb_diff, macro_mean, macro_ucb, True


def evaluate_guard_step(
    global_model: BaseIDSModel,
    aggregate_d_t: torch.Tensor,
    eta: float,
    reference_guard: Dict[int, torch.Tensor],
    base_guard_losses: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, float]:
    """Compatibility wrapper returning (mean_diff, macro_mean)."""
    mean_diff, _, macro_mean, _, _ = evaluate_guard_step_uncertainty(
        global_model=global_model,
        aggregate_d_t=aggregate_d_t,
        eta=eta,
        reference_guard=reference_guard,
        base_guard_losses=base_guard_losses,
        device=device,
    )
    return mean_diff, macro_mean


def select_backtracking_step(
    global_model: BaseIDSModel,
    aggregate_d_t: torch.Tensor,
    reference_guard: Dict[int, torch.Tensor],
    b_c: Optional[np.ndarray],
    b_avg: float,
    device: torch.device,
    candidate_steps: Optional[List[float]] = None,
    b_c_rel: float = 0.05,
    L_floor: float = 0.01,
    min_guard_samples: int = 1,
) -> Tuple[Optional[float], Optional[np.ndarray], Dict[float, Dict]]:
    """
    Selects largest valid backtracking step eta_t satisfying simultaneous UCB bound:
        eta_t = max { eta in E : UCB_c(eta) <= b_c^abs + b_c^rel * max(L_c, L_floor) forall c,
                                 macro_UCB(eta) <= b_avg }
    """
    steps = candidate_steps or GUARD_STEPS
    steps = sorted(steps, reverse=True) # Search largest step first

    num_classes = global_model.num_classes
    base_losses = compute_classwise_ref_loss(global_model, reference_guard, device)

    # Classwise absolute tolerances
    if b_c is None or len(b_c) != num_classes:
        b_c_abs = np.full(num_classes, 0.10, dtype=np.float64)
    else:
        b_c_abs = np.array(b_c, dtype=np.float64)

    # Classwise total upper thresholds: b_c^abs + b_c^rel * max(L_c, L_floor)
    total_thresholds = b_c_abs + b_c_rel * np.maximum(base_losses, L_floor)

    audit = {}

    for eta in steps:
        mean_diff, ucb_diff, macro_mean, macro_ucb, support_valid = evaluate_guard_step_uncertainty(
            global_model=global_model,
            aggregate_d_t=aggregate_d_t,
            eta=eta,
            reference_guard=reference_guard,
            base_guard_losses=base_losses,
            device=device,
            min_guard_samples=min_guard_samples,
        )

        if not support_valid:
            audit[eta] = {
                "support_valid": False,
                "passed": False,
                "reason": "missing_or_undersupported_guard_class",
            }
            continue

        passed_classwise = bool(np.all(ucb_diff <= total_thresholds))
        passed_avg = bool(macro_ucb <= b_avg)
        passed = passed_classwise and passed_avg

        audit[eta] = {
            "mean_D_c": mean_diff.tolist(),
            "ucb_D_c": ucb_diff.tolist(),
            "thresholds": total_thresholds.tolist(),
            "macro_mean": macro_mean,
            "macro_ucb": macro_ucb,
            "b_avg": b_avg,
            "passed_classwise": passed_classwise,
            "passed_avg": passed_avg,
            "passed": passed,
            "support_valid": True,
        }

        if passed:
            return eta, ucb_diff, audit

    return None, None, audit


def apply_global_update(
    global_model: BaseIDSModel,
    aggregate_d_t: torch.Tensor,
    eta_t: float,
) -> None:
    """
    Applies accepted aggregate update to global model (Equation eq:global_update_v3):
        theta_{t+1} = theta_t + eta_t * d_t
    """
    flat_params = global_model.extract_flat_parameters()
    step_displacement = (eta_t * aggregate_d_t).to(flat_params.device)
    global_model.load_flat_parameters(flat_params + step_displacement)
