"""
Federated client partitioning with Dirichlet non-IID and IID splits.
Ensures exact sample conservation and deterministic seed streams.
"""

from typing import Dict, List
import numpy as np


def partition_dirichlet_non_iid(
    labels: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int,
    min_samples_per_client: int = 10,
) -> Dict[int, np.ndarray]:
    """
    Partitions indices among K clients using a Dirichlet(alpha) distribution.
    Guarantees sample conservation: each sample index appears in exactly one client.
    """
    rng = np.random.RandomState(seed)
    num_classes = len(np.unique(labels))
    client_indices: Dict[int, List[int]] = {i: [] for i in range(num_clients)}

    for c in range(num_classes):
        class_idx = np.where(labels == c)[0]
        rng.shuffle(class_idx)

        # Draw proportions from Dirichlet(alpha, ..., alpha)
        proportions = rng.dirichlet(np.full(num_clients, alpha))
        # Scale to class sample counts
        proportions = proportions / proportions.sum()
        splits = (np.cumsum(proportions) * len(class_idx)).astype(int)[:-1]

        assigned_splits = np.split(class_idx, splits)
        for i in range(num_clients):
            client_indices[i].extend(assigned_splits[i].tolist())

    # Convert to sorted numpy arrays
    final_partitions = {}
    for i in range(num_clients):
        rng.shuffle(client_indices[i])
        final_partitions[i] = np.array(client_indices[i], dtype=np.int64)

    return final_partitions


def partition_iid(
    labels: np.ndarray,
    num_clients: int,
    seed: int,
) -> Dict[int, np.ndarray]:
    """
    Uniform IID random partition among K clients.
    """
    rng = np.random.RandomState(seed)
    all_indices = np.arange(len(labels))
    rng.shuffle(all_indices)

    splits = np.array_split(all_indices, num_clients)
    return {i: splits[i].astype(np.int64) for i in range(num_clients)}
