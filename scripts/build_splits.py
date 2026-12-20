"""
Partitioning and split builder script (Section 4 of IMPLEMENTATION_INSTRUCTIONS.md).
Splits raw data into Private Train (65%), Development (20%), and Sealed Test (15%),
then builds client partitions (Dirichlet alpha=0.3) and server reference sets (probe, guard, calibration).
Guarantees strictly zero data leakage: preprocessor is fitted exclusively on calibration data.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from twincred.datasets.group_split import create_top_level_splits, partition_development_cohort
from twincred.datasets.ingest import load_and_validate_tabular_data
from twincred.datasets.label_map import CICIOT2023_LABEL_MAP, EDGE_IIOTSET_LABEL_MAP
from twincred.datasets.partition import partition_dirichlet_non_iid
from twincred.datasets.preprocess import FeaturePreprocessor
from twincred.datasets.schema import CICIOT2023_SCHEMA, EDGE_IIOTSET_SCHEMA
from twincred.utils.atomic_io import atomic_write_json
from twincred.utils.hashing import hash_bytes, hash_dict, hash_file
from twincred.utils.logging import get_logger

logger = get_logger("build_splits")


def build_splits(
    dataset_name: str,
    raw_path: Path,
    output_dir: Path,
    seed: int = 7,
    num_clients: int = 10,
    alpha: float = 0.3,
    max_rows: int = None,
    samples_per_class: int = 64,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"=== Building Splits for {dataset_name} ===")
    logger.info(f"Seed: {seed} | Clients: {num_clients} | Alpha: {alpha} | Max rows: {max_rows}")
    logger.info(f"Raw source path: {raw_path}")

    # 1. Select schema and label map
    if dataset_name.lower() == "ciciot2023":
        schema = CICIOT2023_SCHEMA
        label_map = CICIOT2023_LABEL_MAP
    elif dataset_name.lower() == "edge_iiotset":
        schema = EDGE_IIOTSET_SCHEMA
        label_map = EDGE_IIOTSET_LABEL_MAP
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # 2. Ingest data
    logger.info("Loading tabular data in chunks...")
    features, labels, feature_names = load_and_validate_tabular_data(
        file_path=raw_path,
        schema=schema,
        label_map=label_map,
        max_total_rows=max_rows,
    )
    total_samples, total_features = features.shape
    unique_classes = np.unique(labels)
    logger.info(f"Ingested {total_samples} samples, {total_features} features, classes={unique_classes}")

    # 3. Create top-level 65 / 20 / 15 splits
    train_idx, dev_idx, test_idx = create_top_level_splits(
        labels=labels,
        seed=seed,
        train_ratio=0.65,
        dev_ratio=0.20,
        test_ratio=0.15,
    )
    logger.info(f"Top-level splits: Train={len(train_idx)}, Dev={len(dev_idx)}, Test={len(test_idx)}")

    # Verify disjointness
    assert len(set(train_idx) & set(dev_idx)) == 0, "Train and Dev intersect!"
    assert len(set(train_idx) & set(test_idx)) == 0, "Train and Test intersect!"
    assert len(set(dev_idx) & set(test_idx)) == 0, "Dev and Test intersect!"

    # 4. Partition development cohort into probe, guard, calibration
    dev_cohort = partition_development_cohort(
        dev_labels=labels[dev_idx],
        seed=seed,
        samples_per_class_probe=samples_per_class,
        samples_per_class_guard=samples_per_class,
    )
    probe_idx = dev_idx[dev_cohort["probe"]]
    guard_idx = dev_idx[dev_cohort["guard"]]
    cal_idx = dev_idx[dev_cohort["calibration"]]

    logger.info(
        f"Dev cohort splits: Probe={len(probe_idx)}, Guard={len(guard_idx)}, "
        f"Calibration={len(cal_idx)}"
    )

    # Verify dev disjointness
    assert len(set(probe_idx) & set(guard_idx)) == 0, "Probe and Guard intersect!"
    assert len(set(probe_idx) & set(cal_idx)) == 0, "Probe and Calibration intersect!"
    assert len(set(guard_idx) & set(cal_idx)) == 0, "Guard and Calibration intersect!"

    # 5. Fit FeaturePreprocessor STRICTLY on Calibration features ONLY
    logger.info("Fitting FeaturePreprocessor strictly on calibration set...")
    preprocessor = FeaturePreprocessor()
    preprocessor.fit(features[cal_idx], feature_names)
    scaler_path = output_dir / "fitted_scaler.json"
    preprocessor.save(scaler_path)
    logger.info(f"Scaler saved to {scaler_path.name} (SHA-256: {preprocessor.transform_hash[:16]})")

    # 6. Partition Private Training Data into K clients via Dirichlet(alpha)
    train_labels = labels[train_idx]
    client_local_splits = partition_dirichlet_non_iid(
        labels=train_labels,
        num_clients=num_clients,
        alpha=alpha,
        seed=seed,
    )
    # Map back to global indices
    client_partitions: Dict[int, np.ndarray] = {}
    client_sizes: Dict[str, int] = {}
    client_class_counts: Dict[str, Dict[str, int]] = {}

    for cid, local_idx in client_local_splits.items():
        global_client_idx = train_idx[local_idx]
        client_partitions[cid] = global_client_idx
        client_sizes[f"client_{cid}"] = len(global_client_idx)

        # Compute per-client class histogram
        c_labels = labels[global_client_idx]
        counts = {str(c): int(np.sum(c_labels == c)) for c in unique_classes}
        client_class_counts[f"client_{cid}"] = counts
        logger.info(f"Client {cid}: {len(global_client_idx)} samples")

    # Verify client sample conservation
    all_client_idx = np.concatenate(list(client_partitions.values()))
    assert len(all_client_idx) == len(train_idx), "Sample conservation failed!"
    assert len(set(all_client_idx)) == len(train_idx), "Duplicate assignment in client pool!"

    # 7. Save partitions, indices, and sampled features/labels
    npz_data = {
        "features": features,
        "labels": labels,
        "train_idx": train_idx,
        "dev_idx": dev_idx,
        "test_idx": test_idx,
        "probe_idx": probe_idx,
        "guard_idx": guard_idx,
        "cal_idx": cal_idx,
    }
    for cid, idxs in client_partitions.items():
        npz_data[f"client_{cid}_idx"] = idxs

    npz_path = output_dir / "partitions.npz"
    np.savez_compressed(npz_path, **npz_data)
    logger.info(f"Partitions saved to {npz_path}")

    # 8. Create audit metadata
    meta = {
        "dataset": dataset_name,
        "seed": seed,
        "num_clients": num_clients,
        "alpha": alpha,
        "total_samples": int(total_samples),
        "total_features": int(total_features),
        "feature_names": feature_names,
        "num_classes": len(unique_classes),
        "classes": [int(c) for c in unique_classes],
        "split_counts": {
            "train": int(len(train_idx)),
            "dev": int(len(dev_idx)),
            "test": int(len(test_idx)),
            "probe": int(len(probe_idx)),
            "guard": int(len(guard_idx)),
            "calibration": int(len(cal_idx)),
        },
        "client_sizes": client_sizes,
        "client_class_counts": client_class_counts,
        "transform_hash": preprocessor.transform_hash,
        "raw_source_hash": hash_bytes(np.ascontiguousarray(labels).tobytes()),
    }

    meta_path = output_dir / "split_meta.json"
    atomic_write_json(meta_path, meta)
    logger.info(f"Metadata written to {meta_path}")
    logger.info(f"=== Successfully built splits for {dataset_name} ===")
    return meta


def main():
    parser = argparse.ArgumentParser(description="Build disjoint client partitions and server reference splits.")
    parser.add_argument("--dataset", choices=["ciciot2023", "edge_iiotset"], required=True)
    parser.add_argument("--raw-path", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    # Resolve default paths
    if args.raw_path is None:
        if args.dataset == "ciciot2023":
            args.raw_path = Path("data/raw/ciciot2023/ciciot23_link/train/train.csv")
        else:
            args.raw_path = Path("data/raw/edge_iiotset/edge_iiot_link/ML-EdgeIIoT-dataset.csv")

    if args.output_dir is None:
        args.output_dir = Path(f"data/splits/{args.dataset}_seed{args.seed}")

    build_splits(
        dataset_name=args.dataset,
        raw_path=args.raw_path,
        output_dir=args.output_dir,
        seed=args.seed,
        num_clients=args.num_clients,
        alpha=args.alpha,
        max_rows=args.max_rows,
    )


if __name__ == "__main__":
    main()
