import json
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    root = Path(__file__).resolve().parent.parent
    runs_dir = root / "runs"
    cic_dir = runs_dir / "full_experiments_matrix"
    edge_dir = runs_dir / "edge_iiotset_matrix"
    master_dir = runs_dir / "master_matrix"
    master_dir.mkdir(parents=True, exist_ok=True)

    files_to_merge = [
        "classification_seed_metrics.csv",
        "ablation_seed_metrics.csv",
        "client_screening_round.csv",
        "guard_round.csv",
        "overhead_round.csv",
        "per_class_metrics.csv",
    ]

    merged_dfs = {}
    for fname in files_to_merge:
        df_cic = pd.read_csv(cic_dir / fname)
        df_edge = pd.read_csv(edge_dir / fname)
        df_merged = pd.concat([df_cic, df_edge], ignore_index=True)
        df_merged.to_csv(master_dir / fname, index=False)
        merged_dfs[fname] = df_merged
        print(f"Merged {fname}: {len(df_cic)} (CIC) + {len(df_edge)} (Edge) = {len(df_merged)} total rows.")

    # 1. Method Performance Aggregations (mean +- std)
    clf = merged_dfs["classification_seed_metrics.csv"]
    methods_order = ["FedAvg", "TrimmedMean", "TrustFed-IDS", "adapted_FL_TWIN", "TwinCred-FL"]
    attacks_order = ["clean", "sign_flip", "gaussian_noise", "label_flip", "model_replacement"]

    agg_records = []
    for d_name in ["CICIoT2023", "Edge-IIoTset"]:
        df_d = clf[clf["dataset"] == d_name]
        for att in attacks_order:
            df_att = df_d[df_d["condition"] == att]
            for m in methods_order:
                df_m = df_att[df_att["method"] == m]
                if len(df_m) == 0:
                    continue
                agg_records.append({
                    "dataset": d_name,
                    "condition": att,
                    "method": m,
                    "macro_f1_mean": df_m["macro_f1"].mean(),
                    "macro_f1_std": df_m["macro_f1"].std(),
                    "bal_acc_mean": df_m["balanced_accuracy"].mean(),
                    "bal_acc_std": df_m["balanced_accuracy"].std(),
                    "benign_fpr_mean": df_m["benign_fpr"].mean(),
                    "benign_fpr_std": df_m["benign_fpr"].std(),
                    "worst_recall_mean": df_m["worst_class_recall"].mean(),
                    "worst_recall_std": df_m["worst_class_recall"].std(),
                    "round_time_mean": df_m["avg_round_time_sec"].mean(),
                    "round_time_std": df_m["avg_round_time_sec"].std(),
                    "accepted_rounds_mean": df_m["accepted_rounds"].mean(),
                })

    df_agg = pd.DataFrame(agg_records)
    df_agg.to_csv(master_dir / "aggregated_classification_summary.csv", index=False)

    # 2. Ablations Aggregations
    abl = merged_dfs["ablation_seed_metrics.csv"]
    abl_agg_records = []
    for d_name in ["CICIoT2023", "Edge-IIoTset"]:
        df_d = abl[abl["dataset"] == d_name]
        for abl_id in ["A1", "A2", "A3", "A4", "A5", "A6"]:
            df_a = df_d[df_d["ablation_id"] == abl_id]
            if len(df_a) == 0:
                continue
            abl_agg_records.append({
                "dataset": d_name,
                "ablation_id": abl_id,
                "ablation_name": df_a["ablation_name"].iloc[0],
                "macro_f1_mean": df_a["macro_f1"].mean(),
                "macro_f1_std": df_a["macro_f1"].std(),
                "bal_acc_mean": df_a["balanced_accuracy"].mean(),
                "bal_acc_std": df_a["balanced_accuracy"].std(),
                "benign_fpr_mean": df_a["benign_fpr"].mean(),
                "benign_fpr_std": df_a["benign_fpr"].std(),
                "worst_recall_mean": df_a["worst_class_recall"].mean(),
                "worst_recall_std": df_a["worst_class_recall"].std(),
            })
    df_abl_agg = pd.DataFrame(abl_agg_records)
    df_abl_agg.to_csv(master_dir / "aggregated_ablation_summary.csv", index=False)

    # 3. Client Screening Accuracy
    scr = merged_dfs["client_screening_round.csv"]
    scr_summary = []
    for d_name in ["CICIoT2023", "Edge-IIoTset"]:
        df_d = scr[scr["dataset"] == d_name]
        for att in ["sign_flip", "gaussian_noise", "label_flip", "model_replacement"]:
            df_att = df_d[df_d["attack_type"] == att]
            adv = df_att[df_att["is_adversary"] == True]
            benign = df_att[df_att["is_adversary"] == False]
            # True Positive: Adversary rejected (eligible == False)
            tp = (adv["is_eligible"] == False).sum()
            fn = (adv["is_eligible"] == True).sum()
            # False Positive: Benign client rejected (eligible == False)
            fp = (benign["is_eligible"] == False).sum()
            tn = (benign["is_eligible"] == True).sum()
            
            tpr = tp / max(1, tp + fn)
            fpr = fp / max(1, fp + tn)
            scr_summary.append({
                "dataset": d_name,
                "attack_type": att,
                "adversary_rejection_rate (TPR)": tpr,
                "benign_rejection_rate (FPR)": fpr,
                "mean_adversary_credibility": adv["credibility"].mean(),
                "mean_benign_credibility": benign["credibility"].mean(),
            })
    df_scr_summary = pd.DataFrame(scr_summary)
    df_scr_summary.to_csv(master_dir / "client_screening_summary.csv", index=False)

    # 4. Master Unified JSON Deliverable
    master_dict = {
        "datasets": ["CICIoT2023", "Edge-IIoTset"],
        "seeds": [7, 11, 17, 23, 31],
        "methods": methods_order,
        "attacks": attacks_order,
        "classification_aggregated": df_agg.to_dict(orient="records"),
        "ablations_aggregated": df_abl_agg.to_dict(orient="records"),
        "screening_aggregated": df_scr_summary.to_dict(orient="records"),
    }
    with open(master_dir / "unified_experimental_results.json", "w", encoding="utf-8") as f:
        json.dump(master_dict, f, indent=2)

    print("\nSuccessfully compiled master deliverables in runs/master_matrix/")

if __name__ == "__main__":
    main()
