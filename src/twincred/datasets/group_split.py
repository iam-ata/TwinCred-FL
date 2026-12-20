"""
Disjoint dataset splitting: Private Train (65%), Server Development (20%), Sealed Test (15%).
Development is further partitioned into disjoint:
- Probe set (64/class)
- Guard set (64/class)
- Calibration set (for preprocessor and quantile fitting)
- Model-validation set
"""

from typing import Dict, List, Tuple
import numpy as np


def create_top_level_splits(
    labels: np.ndarray,
    seed: int,
    train_ratio: float = 0.65,
    dev_ratio: float = 0.20,
    test_ratio: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Stratified split into Train, Development, and Sealed Test.
    """
    rng = np.random.RandomState(seed)
    num_classes = len(np.unique(labels))

    train_idx, dev_idx, test_idx = [], [], []

    for c in range(num_classes):
        c_indices = np.where(labels == c)[0]
        rng.shuffle(c_indices)
        n = len(c_indices)

        n_train = int(n * train_ratio)
        n_dev = int(n * dev_ratio)

        train_idx.extend(c_indices[:n_train])
        dev_idx.extend(c_indices[n_train : n_train + n_dev])
        test_idx.extend(c_indices[n_train + n_dev :])

    return (
        np.array(train_idx, dtype=np.int64),
        np.array(dev_idx, dtype=np.int64),
        np.array(test_idx, dtype=np.int64),
    )


def partition_development_cohort(
    dev_labels: np.ndarray,
    seed: int,
    samples_per_class_probe: int = 64,
    samples_per_class_guard: int = 64,
) -> Dict[str, np.ndarray]:
    """
    Disjointly partitions development pool into:
    - probe: 64 per class
    - guard: 64 per class (strictly disjoint from probe!)
    - calibration: remaining development samples (for preprocessor and quantiles)
    """
    rng = np.random.RandomState(seed)
    num_classes = len(np.unique(dev_labels))

    probe_idx, guard_idx, calib_idx = [], [], []

    for c in range(num_classes):
        c_indices = np.where(dev_labels == c)[0]
        rng.shuffle(c_indices)
        n = len(c_indices)

        n_probe = min(samples_per_class_probe, n // 3)
        n_guard = min(samples_per_class_guard, (n - n_probe) // 2)

        probe_idx.extend(c_indices[:n_probe])
        guard_idx.extend(c_indices[n_probe : n_probe + n_guard])
        calib_idx.extend(c_indices[n_probe + n_guard :])

    return {
        "probe": np.array(probe_idx, dtype=np.int64),
        "guard": np.array(guard_idx, dtype=np.int64),
        "calibration": np.array(calib_idx, dtype=np.int64),
    }
