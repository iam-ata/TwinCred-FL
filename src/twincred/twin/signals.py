"""
Core risk signals: parameter clipping, class harm, twin innovation,
and coordinate geometry according to UPDATE.md Sections 11, 13, 14, 16.
Equations:
- eq:clip_v3: L2 parameter displacement clipping
- eq:directional_v3: Directional conflict term
- eq:class_harm_v3 & eq:harm_v3: Sparse-plus-tail class harm
- eq:residual_v3 & eq:innovation_v3: Sparse-plus-tail behavioral innovation
- eq:geometry_v3: Coordinate-median geometry discrepancy with activity detection
"""

import math
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import torch


def compute_cvar(scores: np.ndarray, q: float = 0.8) -> float:
    """
    Computes Conditional Value-at-Risk (CVaR_q):
    The mean of the largest ceil((1 - q) * C_d) values.
    """
    if len(scores) == 0:
        return 0.0
    k = max(1, math.ceil((1.0 - q) * len(scores)))
    sorted_scores = np.sort(scores)
    top_k = sorted_scores[-k:]
    return float(np.mean(top_k))


def clip_update_displacement(
    update: torch.Tensor,
    clipping_bound_B: float,
    epsilon: float = 1e-7,
) -> Tuple[torch.Tensor, float, float]:
    """
    Implements global L2 displacement clipping (Equation eq:clip_v3):
        u_bar_{i,t} = u_{i,t} * min(1, B / (||u_{i,t}||_2 + epsilon))
    Returns:
        (clipped_update, original_norm, clipped_norm)
    """
    orig_norm = float(torch.norm(update, p=2).item())
    scale = min(1.0, clipping_bound_B / (orig_norm + epsilon))
    clipped = update * scale
    clipped_norm = float(torch.norm(clipped, p=2).item())
    return clipped, orig_norm, clipped_norm


def compute_directional_conflict(
    grad_loss: torch.Tensor,
    u_bar: torch.Tensor,
    epsilon: float = 1e-7,
) -> float:
    """
    Computes directional conflict A_{i,t}^c (Equation eq:directional_v3):
        A_{i,t}^c = [ <g_t^c, u_bar_{i,t}> / (||g_t^c||_2 * ||u_bar_{i,t}||_2 + epsilon) ]_+
    where [x]_+ = max(0, x).
    A positive value indicates that the update points partly in a local loss-increasing direction.
    """
    g_norm = torch.norm(grad_loss, p=2).item()
    u_norm = torch.norm(u_bar, p=2).item()
    if g_norm < epsilon or u_norm < epsilon:
        return 0.0
    if u_bar.device != grad_loss.device:
        u_bar = u_bar.to(grad_loss.device)
    dot_val = torch.dot(grad_loss, u_bar).item()
    cos_val = dot_val / ((g_norm * u_norm) + epsilon)
    return float(max(0.0, cos_val))


def compute_class_harm(
    z_effects: np.ndarray,
    harm_allowance_d: np.ndarray,
    directional_conflicts: Optional[np.ndarray] = None,
    lambda_dir: float = 0.25,
    lambda_max: float = 0.50,
    q: float = 0.8,
) -> float:
    """
    Implements sparse-plus-tail class-harm indicator H_{i,t} (Equations eq:class_harm_v3, eq:harm_v3):
        h_{i,t}^c = [ -z_{i,t}^c - d_c ]_+ + lambda_dir * A_{i,t}^c
        H_{i,t} = lambda_max * max_c h_{i,t}^c + (1 - lambda_max) * CVaR_q({h_{i,t}^c})
    """
    excess_negative = np.maximum(0.0, -z_effects - harm_allowance_d)
    if directional_conflicts is not None and len(directional_conflicts) == len(z_effects):
        h_c = excess_negative + lambda_dir * np.array(directional_conflicts, dtype=np.float64)
    else:
        h_c = excess_negative

    max_harm = float(np.max(h_c)) if len(h_c) > 0 else 0.0
    tail_harm = compute_cvar(h_c, q=q)
    return float(lambda_max * max_harm + (1.0 - lambda_max) * tail_harm)


def compute_twin_innovation(
    z_effects: np.ndarray,
    predicted_mu: np.ndarray,
    twin_var: np.ndarray,
    s0_sq: float = 0.01,
    lambda_s: float = 0.50,
    q: float = 0.8,
    epsilon: float = 1e-7,
    use_median_only: bool = False,
) -> float:
    """
    Implements sparse-plus-tail behavioral innovation I_{i,t} (Equations eq:residual_v3, eq:innovation_v3):
        delta_{i,t}^c = |z_{i,t}^c - mu_tilde_{i,t}^c| / (sqrt(v_{i,t}^c + s0^2) + epsilon)
        I_{i,t} = lambda_s * max_c delta_{i,t}^c + (1 - lambda_s) * CVaR_q({delta_{i,t}^c})

    For ablation A7, use_median_only=True returns med_c delta_{i,t}^c.
    """
    residual = np.abs(z_effects - predicted_mu)
    denom = np.sqrt(np.maximum(0.0, twin_var) + s0_sq) + epsilon
    delta_c = residual / denom

    if use_median_only:
        return float(np.median(delta_c))

    max_delta = float(np.max(delta_c)) if len(delta_c) > 0 else 0.0
    tail_delta = compute_cvar(delta_c, q=q)
    return float(lambda_s * max_delta + (1.0 - lambda_s) * tail_delta)


def compute_geometry_discrepancy(
    client_update: torch.Tensor,
    cohort_median_vector: torch.Tensor,
    epsilon: float = 1e-7,
    epsilon_activity: float = 1e-5,
    return_activity: bool = False,
) -> Union[float, Tuple[float, bool]]:
    """
    Implements angular coordinate-median geometry G_{i,t} (Equation eq:geometry_v3):
        G_{i,t} = 0.5 * (1 - <u_bar_{i,t}, m_t> / (||u_bar_{i,t}||_2 * ||m_t||_2 + epsilon))
    Normalized into [0, 1].

    Returns:
        G_{i,t} if return_activity is False, or (G_{i,t}, is_active) if return_activity is True.
        where is_active is False if ||client_update|| < epsilon_activity (no-op update).
    """
    u_norm = float(torch.norm(client_update, p=2).item())
    m_norm = float(torch.norm(cohort_median_vector, p=2).item())

    if u_norm < epsilon_activity:
        # No-op activity: zero aggregation weight later, neutral geometry
        return (0.5, False) if return_activity else 0.5

    if m_norm < epsilon:
        # Cohort median is negligible -> geometry unavailable / neutral
        return (0.5, True) if return_activity else 0.5

    if cohort_median_vector.device != client_update.device:
        cohort_median_vector = cohort_median_vector.to(client_update.device)

    cos_sim = torch.dot(client_update, cohort_median_vector).item() / ((u_norm * m_norm) + epsilon)
    cos_sim = float(np.clip(cos_sim, -1.0, 1.0))
    G = float(0.5 * (1.0 - cos_sim))
    return (G, True) if return_activity else G
