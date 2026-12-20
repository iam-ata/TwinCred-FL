import numpy as np
import pytest
from twincred.evaluation.metrics import compute_classification_metrics, compute_per_class_metrics


def test_metrics_v3_definitions():
    # 3 classes: 0 = Benign, 1 = Attack A, 2 = Attack B
    # Let's construct known y_true and y_pred
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 2])
    y_pred = np.array([0, 0, 1, 2, 1, 1, 0, 1, 2, 0])

    class_names = ["Benign", "AttackA", "AttackB"]
    metrics = compute_classification_metrics(y_true, y_pred, num_classes=3, class_names=class_names)

    # In y_true, Benign (0) has 4 instances:
    # 2 predicted as 0 (TP), 1 predicted as 1 (FP for 1), 1 predicted as 2 (FP for 2)
    # Recall of benign = 2 / 4 = 0.50
    # Benign FAR = 1 - Recall = 0.50
    assert metrics["benign_recall"] == 0.50
    assert metrics["benign_far"] == 0.50
    assert metrics["benign_fpr"] == 0.50

    # In y_true, Attacks are classes 1 (4 instances) and 2 (2 instances) -> total 6 attack instances
    # Missed as benign: instances of class 1 or 2 predicted as 0.
    # Class 1: 1 predicted as 0.
    # Class 2: 1 predicted as 0.
    # Total missed as benign = 2 / 6 = 1/3
    assert abs(metrics["attack_as_benign_miss_rate"] - (2.0 / 6.0)) < 1e-6
    assert abs(metrics["attack_detection_rate"] - (4.0 / 6.0)) < 1e-6

    # Worst class recall:
    # Class 0 recall: 2/4 = 0.50
    # Class 1 recall: 3/4 = 0.75
    # Class 2 recall: 1/2 = 0.50
    assert metrics["worst_class_recall"] == 0.50
    assert metrics["worst_class_name"] in ["Benign", "AttackB"]
    assert "confusion_matrix" in metrics


def test_per_class_metrics_names():
    y_true = np.array([0, 1, 2])
    y_pred = np.array([0, 1, 2])
    class_names = ["Normal", "DDoS", "PortScan"]
    pc = compute_per_class_metrics(y_true, y_pred, num_classes=3, class_names=class_names)
    assert pc[0]["class_name"] == "Normal"
    assert pc[1]["class_name"] == "DDoS"
    assert pc[2]["class_name"] == "PortScan"
