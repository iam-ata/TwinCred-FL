import pandas as pd

df = pd.read_csv("runs/master_matrix/aggregated_classification_summary.csv")
for d in ["CICIoT2023", "Edge-IIoTset"]:
    print(f"\n==========================================")
    print(f"=== DATASET: {d} ===")
    print(f"==========================================")
    sub = df[df["dataset"] == d]
    for att in ["clean", "sign_flip", "gaussian_noise", "label_flip", "model_replacement"]:
        print(f"\n--- Condition: {att} ---")
        sub_att = sub[sub["condition"] == att]
        for _, r in sub_att.iterrows():
            m = r['method']
            f1 = f"{r['macro_f1_mean']:.4f} ± {r['macro_f1_std']:.4f}"
            acc = f"{r['bal_acc_mean']:.4f}"
            fpr = f"{r['benign_fpr_mean']:.4f} ± {r['benign_fpr_std']:.4f}"
            w_rec = f"{r['worst_recall_mean']:.4f}"
            t = f"{r['round_time_mean']:.2f}s"
            print(f"{m:<18} | Macro-F1: {f1:<16} | BalAcc: {acc:<6} | Benign FPR: {fpr:<16} | WorstRec: {w_rec:<6} | Time: {t}")

print("\n\n==========================================")
print("=== ABLATION SUMMARY ===")
print("==========================================")
df_abl = pd.read_csv("runs/master_matrix/aggregated_ablation_summary.csv")
for d in ["CICIoT2023", "Edge-IIoTset"]:
    print(f"\n--- Dataset: {d} ---")
    sub = df_abl[df_abl["dataset"] == d]
    for _, r in sub.iterrows():
        a_id = r['ablation_id']
        name = r['ablation_name']
        f1 = f"{r['macro_f1_mean']:.4f} ± {r['macro_f1_std']:.4f}"
        acc = f"{r['bal_acc_mean']:.4f}"
        fpr = f"{r['benign_fpr_mean']:.4f} ± {r['benign_fpr_std']:.4f}"
        w_rec = f"{r['worst_recall_mean']:.4f}"
        print(f"{a_id} ({name:<20}) | Macro-F1: {f1:<16} | BalAcc: {acc:<6} | Benign FPR: {fpr:<16} | WorstRec: {w_rec}")

print("\n\n==========================================")
print("=== CLIENT SCREENING SUMMARY ===")
print("==========================================")
df_scr = pd.read_csv("runs/master_matrix/client_screening_summary.csv")
print(df_scr.to_string(index=False))
