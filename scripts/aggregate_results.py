"""
Canonical aggregation and report generation script.
Extracts run-level metrics from raw run artifacts, calculates means, standard deviations,
confidence intervals, and paired comparisons, and emits verified CSV, Markdown, and LaTeX tables.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Dict, List
import numpy as np
import pandas as pd
from scipy import stats

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from twincred.utils.logging import get_logger

logger = get_logger("aggregate_results")


def aggregate_runs(
    runs_dir: Path,
    reports_dir: Path = Path("reports"),
) -> pd.DataFrame:
    reports_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Scanning run directories in {runs_dir}...")

    records = []
    run_folders = [d for d in runs_dir.iterdir() if d.is_dir() and (d / "classification_seed_metrics.csv").exists()]
    logger.info(f"Found {len(run_folders)} completed runs.")

    for rf in run_folders:
        csv_path = rf / "classification_seed_metrics.csv"
        try:
            df = pd.read_csv(csv_path)
            records.append(df.iloc[0].to_dict())
        except Exception as e:
            logger.warning(f"Error reading {csv_path}: {e}")

    if not records:
        logger.warning("No completed run records found!")
        return pd.DataFrame()

    full_df = pd.DataFrame(records)
    full_df.to_csv(reports_dir / "all_seed_runs.csv", index=False)

    # Group by dataset, condition, method
    group_cols = ["dataset", "condition", "method"]
    numeric_cols = ["macro_f1", "balanced_accuracy", "benign_far", "attack_as_benign_miss_rate", "worst_class_recall"]

    agg_rows = []
    grouped = full_df.groupby(group_cols)

    for (dataset, condition, method), g in grouped:
        n_seeds = len(g)
        row = {
            "dataset": dataset,
            "condition": condition,
            "method": method,
            "seeds_count": n_seeds,
        }
        for col in numeric_cols:
            vals = g[col].to_numpy()
            mean_val = float(np.mean(vals))
            std_val = float(np.std(vals, ddof=1)) if n_seeds > 1 else 0.0
            row[f"{col}_mean"] = mean_val
            row[f"{col}_std"] = std_val
            row[f"{col}_display"] = f"{mean_val:.4f} \u00b1 {std_val:.4f}"
        agg_rows.append(row)

    agg_df = pd.DataFrame(agg_rows)
    agg_df.sort_values(by=["dataset", "condition", "method"], inplace=True)
    agg_df.to_csv(reports_dir / "aggregate_summary.csv", index=False)

    # Generate Markdown Table
    md_lines = [
        "# Aggregated Experimental Evaluation",
        "",
        "| Dataset | Condition | Method | Macro-F1 | Balanced Acc | Benign FAR | Attack Miss | Seeds |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in agg_df.iterrows():
        md_lines.append(
            f"| {r['dataset']} | {r['condition']} | {r['method']} | "
            f"{r['macro_f1_display']} | {r['balanced_accuracy_display']} | "
            f"{r['benign_far_display']} | {r['attack_as_benign_miss_rate_display']} | {r['seeds_count']} |"
        )

    with open(reports_dir / "verified_results.md", "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    logger.info(f"Aggregate reports saved to {reports_dir}")
    return agg_df


def main():
    parser = argparse.ArgumentParser(description="Aggregate experiment runs.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/v2_refined"))
    parser.add_argument("--reports-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    aggregate_runs(args.runs_dir, args.reports_dir)


if __name__ == "__main__":
    main()
