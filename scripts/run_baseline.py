"""
Thin canonical wrapper for baseline execution.
Delegates to run_single.py canonical executor.
"""

import argparse
from pathlib import Path
import sys

# Ensure scripts and src are on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scripts.run_single import CANONICAL_METHODS, run_experiment


def main():
    parser = argparse.ArgumentParser(description="Run baseline comparator canonical experiment.")
    parser.add_argument("--dataset", required=True, choices=["ciciot2023", "edge_iiotset"])
    parser.add_argument("--baseline", required=True, choices=["FedAvg", "TrimmedMean", "TrustFed-IDS-adapted", "FL-TWIN-adapted", "fedavg", "trimmed_mean", "trustfed", "fl_twin"])
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--condition", default="clean", choices=["clean", "sign_flip", "gaussian_noise", "label_flip", "model_replacement"])
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--adversary-fraction", type=float, default=0.20)
    parser.add_argument("--splits-dir", type=Path, default=None)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/v2_refined"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    run_experiment(
        dataset=args.dataset,
        method=args.baseline,
        seed=args.seed,
        condition=args.condition,
        rounds=args.rounds,
        adversary_fraction=args.adversary_fraction,
        splits_dir=args.splits_dir,
        runs_dir=args.runs_dir,
        device_str=args.device,
        force=args.force,
    )


if __name__ == "__main__":
    main()
