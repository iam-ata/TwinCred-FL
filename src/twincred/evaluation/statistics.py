"""
Statistical aggregation routines across the five locked experimental seeds [7, 11, 17, 23, 31].
Computes sample standard deviation with ddof=1 and paired seed deltas.
"""

from typing import Dict, List, Tuple
import numpy as np


def compute_sample_statistics(values: List[float]) -> Tuple[float, float]:
    """Computes (mean, sample_sd) with ddof=1."""
    if not values:
        return 0.0, 0.0
    arr = np.array(values, dtype=np.float64)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return mean, sd


def compute_paired_seed_delta(
    clean_values: Dict[int, float],
    attacked_values: Dict[int, float],
) -> Dict[str, float]:
    """
    Computes paired change: Delta = Attacked - Clean for each matching seed.
    Returns mean_delta, sd_delta, and per-seed deltas.
    """
    common_seeds = sorted(list(set(clean_values.keys()) & set(attacked_values.keys())))
    deltas = [attacked_values[s] - clean_values[s] for s in common_seeds]

    mean_d, sd_d = compute_sample_statistics(deltas)
    return {
        "mean_delta": mean_d,
        "sd_delta": sd_d,
        "num_paired_seeds": len(common_seeds),
    }
