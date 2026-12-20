"""
Canonical ablation executor script for TwinCred-FL (A1 - A10).
Delegates to run_single.py canonical executor with ablation flags.
"""

import argparse
from pathlib import Path
import sys

# Ensure scripts and src are on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scripts.run_single import run_experiment
from twincred.utils.logging import get_logger

logger = get_logger("run_ablations")

ALL_ABLATIONS = ["A1", "A2", "A3", "A4", "A7", "A8", "A9", "A10"]


def main():
    parser = argparse.ArgumentParser(description="Run TwinCred-FL ablations.")
    parser.add_argument("--dataset", default="ciciot2023", choices=["ciciot2023", "edge_iiotset"])
    parser.add_argument("--ablation", choices=ALL_ABLATIONS + ["all"], default="all")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--condition", default="sign_flip", choices=["clean", "sign_flip", "gaussian_noise", "label_flip", "model_replacement"])
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/v2_refined/ablations"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    ablations_to_run = ALL_ABLATIONS if args.ablation == "all" else [args.ablation]
    logger.info(f"Executing ablations: {ablations_to_run} on {args.dataset}")

    for abl in ablations_to_run:
        logger.info(f"\n>>> Running Ablation: {abl} <<<")
        run_experiment(
            dataset=args.dataset,
            method="TwinCred-FL",
            seed=args.seed,
            condition=args.condition,
            rounds=args.rounds,
            runs_dir=args.runs_dir,
            device_str=args.device,
            ablation=abl,
            force=args.force,
        )


if __name__ == "__main__":
    main()
