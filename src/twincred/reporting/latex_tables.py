"""
Automated LaTeX table generators filling results.tex templates directly from verified CSV records.
Matches tags:
- tab:data_audit
- tab:clean_results
- tab:attacked_results
- tab:credibility_results
- tab:ablations_results
- tab:overhead
"""

from typing import Dict, List
import pandas as pd


def generate_clean_results_latex(df: pd.DataFrame) -> str:
    """
    Generates LaTeX table rows for tab:clean_results.
    Columns: Method, Macro-F1 (Mean +- SD), Balanced Acc, Benign FPR.
    """
    rows = []
    for method, group in df.groupby("method"):
        f1_m, f1_s = group["macro_f1"].mean(), group["macro_f1"].std(ddof=1)
        acc_m, acc_s = group["balanced_accuracy"].mean(), group["balanced_accuracy"].std(ddof=1)
        fpr_m, fpr_s = group["benign_fpr"].mean(), group["benign_fpr"].std(ddof=1)
        row = f"{method} & ${f1_m:.4f} \\pm {f1_s:.4f}$ & ${acc_m:.4f} \\pm {acc_s:.4f}$ & ${fpr_m:.4f} \\pm {fpr_s:.4f}$ \\\\"
        rows.append(row)
    return "\n".join(rows)


def generate_attacked_results_latex(df: pd.DataFrame) -> str:
    """
    Generates LaTeX table rows for tab:attacked_results.
    Columns: Method, Attacked Macro-F1, Delta F1 (Attacked - Clean).
    """
    rows = []
    for method, group in df.groupby("method"):
        att_f1_m, att_f1_s = group["attacked_f1"].mean(), group["attacked_f1"].std(ddof=1)
        delta_m, delta_s = group["delta_f1"].mean(), group["delta_f1"].std(ddof=1)
        row = f"{method} & ${att_f1_m:.4f} \\pm {att_f1_s:.4f}$ & ${delta_m:+.4f} \\pm {delta_s:.4f}$ \\\\"
        rows.append(row)
    return "\n".join(rows)
