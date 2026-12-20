"""
Evaluation metrics computation for TwinCred-FL intrusion detection.
Implements the exact metric definitions required by UPDATE.md Part II:
- Multiclass macro-averaged F1 (with frozen labels)
- Macro precision & macro recall
- Balanced accuracy
- Benign False Alarm Rate (FAR_benign = 1 - Recall_benign)
- Attack-as-benign miss rate (Miss_{attack->benign} = sum_{i!=0} C_{i0} / sum_{i!=0} sum_j C_{ij})
- Aggregate attack detection rate (1 - Miss_{attack->benign})
- Worst-class recall (with class name, ID, and support)
- Confusion matrix generation and verification assertions
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    balanced_accuracy_score,
)


def compute_benign_far(cm: np.ndarray, benign_class_idx: int = 0) -> float:
    """Computes operational benign false alarm rate: FAR_benign = (sum_{j!=0} C_{0j}) / sum_j C_{0j} = 1 - Recall_benign."""
    total_true_benign = np.sum(cm[benign_class_idx, :])
    if total_true_benign == 0:
        return 0.0
    tp_benign = cm[benign_class_idx, benign_class_idx]
    far = float(1.0 - (tp_benign / total_true_benign))
    return max(0.0, min(1.0, far))


def compute_attack_as_benign_miss_rate(cm: np.ndarray, benign_class_idx: int = 0) -> float:
    """Computes Miss_{attack->benign} = (sum_{i!=0} C_{i0}) / (sum_{i!=0} sum_j C_{ij})."""
    num_classes = cm.shape[0]
    attack_indices = [i for i in range(num_classes) if i != benign_class_idx]
    total_true_attacks = sum(np.sum(cm[i, :]) for i in attack_indices)
    if total_true_attacks == 0:
        return 0.0
    attack_missed_as_benign = sum(cm[i, benign_class_idx] for i in attack_indices)
    miss_rate = float(attack_missed_as_benign / total_true_attacks)
    return max(0.0, min(1.0, miss_rate))


def compute_worst_class_recall(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    min_support_threshold: int = 1,
) -> Tuple[float, str, int]:
    """Finds worst class recall among classes with valid test support."""
    num_classes = cm.shape[0]
    valid_recalls = []
    for c in range(num_classes):
        sup = int(np.sum(cm[c, :]))
        if sup >= min_support_threshold:
            rec = float(cm[c, c] / sup)
            c_name = class_names[c] if class_names and c < len(class_names) else str(c)
            valid_recalls.append((rec, c_name, sup))
    if not valid_recalls:
        return (0.0, "None", 0)
    worst = min(valid_recalls, key=lambda x: x[0])
    return worst


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    class_names: Optional[List[str]] = None,
    benign_class_idx: int = 0,
) -> Dict[str, Any]:
    """
    Computes all standard paper evaluation metrics according to UPDATE.md specification.
    """
    labels = list(range(num_classes))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_prec = float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    macro_rec = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))

    # Confusion matrix: rows = true, cols = predicted
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    # 1. Benign Recall & Benign Precision
    tp_benign = cm[benign_class_idx, benign_class_idx]
    total_true_benign = np.sum(cm[benign_class_idx, :])
    total_pred_benign = np.sum(cm[:, benign_class_idx])

    benign_recall = float(tp_benign / total_true_benign) if total_true_benign > 0 else 0.0
    benign_precision = float(tp_benign / total_pred_benign) if total_pred_benign > 0 else 0.0

    # 2. Benign False Alarm Rate (FAR_benign = 1 - Recall_benign)
    # Truly benign records incorrectly classified as attack
    benign_far = float(1.0 - benign_recall) if total_true_benign > 0 else 0.0

    # Verification assertion
    if total_true_benign > 0:
        benign_fp = total_true_benign - tp_benign
        assert abs(benign_far - float(benign_fp / total_true_benign)) < 1e-6, (
            f"Assertion failure: benign_far ({benign_far}) != 1 - benign_recall"
        )

    # 3. Attack-as-benign miss rate (Miss_{attack->benign})
    # Attack records incorrectly classified as benign: sum_{i != 0} C_{i, 0}
    attack_indices = [i for i in range(num_classes) if i != benign_class_idx]
    total_true_attacks = sum(np.sum(cm[i, :]) for i in attack_indices)
    attack_missed_as_benign = sum(cm[i, benign_class_idx] for i in attack_indices)

    if total_true_attacks > 0:
        attack_as_benign_miss_rate = float(attack_missed_as_benign / total_true_attacks)
    else:
        attack_as_benign_miss_rate = 0.0

    # 4. Aggregate attack detection rate
    attack_detection_rate = float(1.0 - attack_as_benign_miss_rate)

    # 5. Worst-class recall among retained classes with valid test support
    class_recalls = []
    class_supports = []
    for c in range(num_classes):
        sup = int(np.sum(cm[c, :]))
        class_supports.append(sup)
        if sup > 0:
            rec = float(cm[c, c] / sup)
            class_recalls.append((rec, c, sup))
        else:
            class_recalls.append((0.0, c, 0))

    valid_recalls = [r for r in class_recalls if r[2] > 0]
    if valid_recalls:
        worst_tuple = min(valid_recalls, key=lambda x: x[0])
        worst_class_recall = worst_tuple[0]
        worst_class_id = worst_tuple[1]
        worst_class_support = worst_tuple[2]
    else:
        worst_class_recall = 0.0
        worst_class_id = 0
        worst_class_support = 0

    worst_class_name = class_names[worst_class_id] if class_names and worst_class_id < len(class_names) else str(worst_class_id)

    # Backward compatibility: keep benign_fpr pointing to benign_far
    benign_fpr = benign_far

    return {
        "macro_f1": macro_f1,
        "macro_precision": macro_prec,
        "macro_recall": macro_rec,
        "balanced_accuracy": bal_acc,
        "benign_far": benign_far,
        "benign_fpr": benign_fpr,
        "benign_recall": benign_recall,
        "benign_precision": benign_precision,
        "attack_as_benign_miss_rate": attack_as_benign_miss_rate,
        "attack_detection_rate": attack_detection_rate,
        "worst_class_recall": worst_class_recall,
        "worst_class_id": worst_class_id,
        "worst_class_name": worst_class_name,
        "worst_class_support": worst_class_support,
        "confusion_matrix": cm,
    }


def compute_per_class_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    class_names: Optional[List[str]] = None,
) -> Dict[int, Dict[str, Any]]:
    """Computes precision, recall, F1, support, and name per class."""
    labels = list(range(num_classes))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    per_class = {}
    for c in range(num_classes):
        tp = cm[c, c]
        fn = np.sum(cm[c, :]) - tp
        fp = np.sum(cm[:, c]) - tp
        support = int(np.sum(cm[c, :]))

        prec = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        rec = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        f1 = float(2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        c_name = class_names[c] if class_names and c < len(class_names) else str(c)

        per_class[c] = {
            "class_id": c,
            "class_name": c_name,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "support": support,
        }
    return per_class
