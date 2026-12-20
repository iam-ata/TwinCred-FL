"""
Publication-ready plotting routines for TwinCred-FL.
Generates vector PDF and PNG figures corresponding to:
- fig:clean_results
- fig:robustness_results
- fig:ablation_results
- fig:overhead_results
"""

from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def set_publication_style():
    """Sets standard IEEE publication style parameters."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 10,
        "axes.labelsize": 11,
        "axes.titlesize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        "figure.titlesize": 12,
        "lines.linewidth": 1.5,
        "grid.alpha": 0.3,
    })


def plot_clean_results(df: pd.DataFrame, output_path: Path) -> None:
    set_publication_style()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 4))
    methods = df["method"].unique()
    x = np.arange(len(methods))

    means = [df[df["method"] == m]["macro_f1"].mean() for m in methods]
    stds = [df[df["method"] == m]["macro_f1"].std(ddof=1) for m in methods]

    ax.bar(x, means, yerr=stds, capsize=4, color="royalblue", alpha=0.8, edgecolor="black")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=15, ha="right")
    ax.set_ylabel("Macro-F1 Score")
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", linestyle="--")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
