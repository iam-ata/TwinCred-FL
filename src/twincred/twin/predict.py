"""
Twin predictive expectation and freshness dynamics (Equations eq:prediction, eq:freshness).
"""

from typing import List, Optional
import numpy as np


def compute_freshness_coefficient(N: int, age: int, nu: float = 3.0, tau_a: float = 5.0) -> float:
    """
    Computes twin freshness weight xi_{i,t} (Equation eq:freshness):
        xi_{i,t} = (1 - exp(-N_{i,t} / nu)) * exp(-A_{i,t} / tau_a)
    Smoothly transitions from cohort median (cold start / stale) to client twin history.
    """
    warmup_factor = 1.0 - np.exp(-float(N) / float(nu))
    age_decay = np.exp(-float(age) / float(tau_a))
    return float(np.clip(warmup_factor * age_decay, 0.0, 1.0))


def compute_predicted_effects(
    twin_mu: np.ndarray,
    N: int,
    age: int,
    cohort_last_effects: Optional[List[np.ndarray]] = None,
    nu: float = 3.0,
    tau_a: float = 5.0,
) -> np.ndarray:
    """
    Computes expected classwise response mu_tilde_{i,t}^c (Equation eq:prediction):
        mu_tilde_{i,t}^c = xi_{i,t} * mu_{i,t}^c + (1 - xi_{i,t}) * med_{j in V_{t-1}} (z_{j,t-1}^c)
    """
    xi = compute_freshness_coefficient(N=N, age=age, nu=nu, tau_a=tau_a)
    num_classes = len(twin_mu)

    if cohort_last_effects and len(cohort_last_effects) > 0:
        stacked = np.stack(cohort_last_effects, axis=0) # [M, C_d]
        cohort_median = np.median(stacked, axis=0)
    else:
        cohort_median = np.zeros(num_classes, dtype=np.float64)

    predicted_mu = xi * twin_mu + (1.0 - xi) * cohort_median
    return predicted_mu
