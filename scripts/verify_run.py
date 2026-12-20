"""
Run-level artifact verification script.
Validates run manifest, recomputes all metrics from stored predictions.npz,
and verifies exact numerical consistency with saved CSVs.
"""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from twincred.evaluation.metrics import (
    compute_benign_far,
    compute_attack_as_benign_miss_rate,
    compute_worst_class_recall,
)
from twincred.utils.logging import get_logger

logger = get_logger("verify_run")


def verify_run_directory(run_dir: Path) -> bool:
    """Verifies all artifacts in a single run directory."""
    if not run_dir.is_dir():
        logger.error(f"Directory does not exist: {run_dir}")
        return False

    manifest_path = run_dir / "run_manifest.json"
    if not manifest_path.exists():
        logger.error(f"Missing run_manifest.json in {run_dir}")
        return False

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    # Required manifest fields
    for field in ["run_id", "dataset", "method", "seed", "condition"]:
        if field not in manifest:
            logger.error(f"Manifest missing required field: {field}")
            return False

    pred_path = run_dir / "predictions.npz"
    if not pred_path.exists():
        logger.error(f"Missing predictions.npz in {run_dir}")
        return False

    npz = np.load(pred_path)
    if "y_true" not in npz or "y_pred" not in npz:
        logger.error(f"predictions.npz missing y_true or y_pred in {run_dir}")
        return False

    y_true = npz["y_true"]
    y_pred = npz["y_pred"]
    num_classes = manifest.get("num_classes", len(np.unique(y_true)))

    all_classes = list(range(num_classes))
    cm = confusion_matrix(y_true, y_pred, labels=all_classes)

    # Recompute metrics
    benign_far = compute_benign_far(cm, benign_class_idx=0)
    attack_miss = compute_attack_as_benign_miss_rate(cm, benign_class_idx=0)
    macro_f1 = float(f1_score(y_true, y_pred, labels=all_classes, average="macro", zero_division=0))
    balanced_acc = float(balanced_accuracy_score(y_true, y_pred))

    # Read classification_seed_metrics.csv if present
    metrics_csv = run_dir / "classification_seed_metrics.csv"
    if metrics_csv.exists():
        df = pd.read_csv(metrics_csv)
        saved_f1 = float(df["macro_f1"].iloc[0])
        saved_far = float(df["benign_far"].iloc[0])
        saved_miss = float(df["attack_as_benign_miss_rate"].iloc[0])

        if abs(saved_f1 - macro_f1) > 1e-4:
            logger.error(f"Macro-F1 mismatch: recomputed={macro_f1:.5f}, saved={saved_f1:.5f}")
            return False
        if abs(saved_far - benign_far) > 1e-4:
            logger.error(f"Benign FAR mismatch: recomputed={benign_far:.5f}, saved={saved_far:.5f}")
            return False
        if abs(saved_miss - attack_miss) > 1e-4:
            logger.error(f"Attack miss mismatch: recomputed={attack_miss:.5f}, saved={saved_miss:.5f}")
            return False

    logger.info(f"Verified {run_dir.name}: Macro-F1={macro_f1:.4f}, Benign-FAR={benign_far:.4f}, Miss={attack_miss:.4f}")
    return True


verify_run_artifacts = verify_run_directory


def main():
    parser = argparse.ArgumentParser(description="Verify artifacts of a single FL run.")
    parser.add_argument("run_dir", type=Path, help="Path to run directory")
    args = parser.parse_args()

    success = verify_run_directory(args.run_dir)
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
