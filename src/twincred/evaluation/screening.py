"""
Screening evaluation against oracle malicious client ground truth.
Computes:
- True Positives (TP): Malicious clients correctly rejected
- False Positives (FP): Honest clients falsely rejected
- True Negatives (TN): Honest clients correctly accepted
- False Negatives (FN): Malicious clients falsely accepted
- False Exclusion Rate (FER): Honest rejected / total honest
"""

from typing import Dict, List, Set


def evaluate_screening_oracle(
    all_selected_clients: List[int],
    accepted_clients: List[int],
    oracle_malicious_clients: Set[int],
) -> Dict[str, float]:
    rejected_clients = set(all_selected_clients) - set(accepted_clients)
    accepted_set = set(accepted_clients)

    tp = len(rejected_clients & oracle_malicious_clients)
    fp = len(rejected_clients - oracle_malicious_clients)
    fn = len(accepted_set & oracle_malicious_clients)
    tn = len(accepted_set - oracle_malicious_clients)

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else 0.0
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    total_honest = tn + fp
    false_exclusion_rate = float(fp / total_honest) if total_honest > 0 else 0.0

    return {
        "TP": float(tp),
        "FP": float(fp),
        "TN": float(tn),
        "FN": float(fn),
        "screening_precision": precision,
        "screening_recall": recall,
        "false_exclusion_rate": false_exclusion_rate,
    }
