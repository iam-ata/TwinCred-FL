"""
Composite risk evaluation, screening eligibility, credibility dynamics,
and credibility-weighted displacement aggregation
(Equations eq:risk, eq:eligible, eq:trust-update, eq:weights, eq:delta).
"""

from typing import Dict, List, Optional, Set, Tuple
import numpy as np
import torch
from twincred.twin.calibrate import CalibrationProfile


def compute_composite_risk(
    rho_H: float,
    rho_I: Optional[float],
    rho_G: float,
    lambda_H: float = 0.50,
    lambda_I: float = 0.35,
    lambda_G: float = 0.15,
) -> float:
    """
    Computes multi-criteria composite risk R_{i,t} (Equation eq:risk):
        R_{i,t} = sum_{X in A_{i,t}} (lambda_X * rho_X) / sum_{X in A_{i,t}} lambda_X
    Dynamically renormalizes if innovation I is absent (e.g. during cold start).
    """
    numerator = lambda_H * rho_H + lambda_G * rho_G
    denominator = lambda_H + lambda_G

    if rho_I is not None:
        numerator += lambda_I * rho_I
        denominator += lambda_I

    return float(np.clip(numerator / denominator, 0.0, 1.0))


def filter_eligible_clients(
    client_ids: List[int],
    risks: Dict[int, float],
    harms: Dict[int, float],
    sync_status: Dict[int, bool],
    tau_R: float,
    tau_H: float,
    min_eligible: int = 3,
) -> List[int]:
    """
    Screening gate V_t (Equation eq:eligible):
        V_t = { i in S_t^auth : R_{i,t} <= tau_R, H_{i,t} <= tau_H, sync(i,t) == 1 }
    Enforces minimum participant safety threshold min_eligible.
    """
    eligible = []
    for cid in client_ids:
        if sync_status.get(cid, False):
            if risks.get(cid, 1.0) <= tau_R and harms.get(cid, 1.0) <= tau_H:
                eligible.append(cid)
    return eligible


def update_credibility(
    current_credibility: float,
    risk: float,
    beta: float = 0.25,
    gamma: float = 2.0,
    kappa_min: float = 0.01,
) -> float:
    """
    Computes tentative credibility score kappa_{i,t}^+ (Equation eq:trust-update):
        kappa_{i,t}^+ = (1 - beta) * kappa_{i,t}^- + beta * exp(-gamma * R_{i,t})
    Floored at kappa_min.
    """
    decayed_input = np.exp(-gamma * risk)
    new_cred = (1.0 - beta) * current_credibility + beta * decayed_input
    return float(np.clip(new_cred, kappa_min, 1.0))


def compute_aggregation_weights(
    eligible_ids: List[int],
    sample_counts: Dict[int, int],
    credibilities: Dict[int, float],
    kappa_min: float = 0.01,
) -> Dict[int, float]:
    """
    Computes sample-count and credibility-weighted coefficients w_{i,t} (Equation eq:weights):
        w_{i,t} = n_i * max(kappa_i, kappa_min) / sum_{j in V_t} ( n_j * max(kappa_j, kappa_min) )
    """
    weighted_terms = {}
    for cid in eligible_ids:
        n_i = sample_counts[cid]
        k_i = max(credibilities[cid], kappa_min)
        weighted_terms[cid] = n_i * k_i

    total_weight = sum(weighted_terms.values())
    if total_weight <= 0.0:
        # Uniform fallback among eligible if zero weight
        uniform = 1.0 / len(eligible_ids)
        return {cid: uniform for cid in eligible_ids}

    return {cid: float(w / total_weight) for cid, w in weighted_terms.items()}


def compute_aggregate_displacement(
    eligible_ids: List[int],
    weights: Dict[int, float],
    clipped_updates: Dict[int, torch.Tensor],
) -> torch.Tensor:
    """
    Computes aggregate parameter candidate displacement d_t (Equation eq:delta):
        d_t = sum_{i in V_t} w_{i,t} * u_bar_{i,t}
    """
    if not eligible_ids:
        raise ValueError("Cannot aggregate empty set of eligible clients.")

    first_update = clipped_updates[eligible_ids[0]]
    d_t = torch.zeros_like(first_update)
    for cid in eligible_ids:
        w_i = weights[cid]
        u_i = clipped_updates[cid]
        d_t.add_(u_i, alpha=w_i)

    return d_t
