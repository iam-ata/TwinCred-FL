"""
Canonical experiment matrix executor.
Executes the full 500-run primary confirmatory matrix:
2 datasets x 5 methods x 5 attack conditions x 10 seeds = 500 primary runs (100 rounds each).
Supports deterministic resume, filtering by dataset/method/condition/seed, and atomic progress tracking.
"""

import argparse
from pathlib import Path
import sys
import time

# Ensure scripts and src are on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from scripts.run_single import CANONICAL_METHODS, CANONICAL_METHOD_NAMES, run_experiment
from twincred.utils.logging import get_logger

logger = get_logger("run_matrix")

DEFAULT_DATASETS = ["ciciot2023", "edge_iiotset"]
DEFAULT_METHODS = ["TwinCred-FL", "FedAvg", "TrimmedMean", "TrustFed-IDS-adapted", "FL-TWIN-adapted"]
DEFAULT_CONDITIONS = ["clean", "sign_flip", "gaussian_noise", "label_flip", "model_replacement"]
DEFAULT_SEEDS = [7, 11, 17, 23, 31, 37, 41, 43, 47, 53]


def main():
    parser = argparse.ArgumentParser(description="Run Full FL Experiment Matrix.")
    parser.add_argument("--datasets", nargs="+", default=DEFAULT_DATASETS)
    parser.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--adversary-fraction", type=float, default=0.20)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/v2_refined"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    total_runs = len(args.datasets) * len(args.methods) * len(args.conditions) * len(args.seeds)
    logger.info(f"=== Starting Primary Experiment Matrix ({total_runs} total runs) ===")
    logger.info(f"Datasets: {args.datasets}")
    logger.info(f"Methods: {args.methods}")
    logger.info(f"Conditions: {args.conditions}")
    logger.info(f"Seeds: {args.seeds}")
    logger.info(f"Rounds: {args.rounds} | Runs Dir: {args.runs_dir}")

    start_matrix_time = time.perf_counter()
    completed = 0
    skipped = 0
    failed = 0

    for d in args.datasets:
        for m in args.methods:
            for c in args.conditions:
                for s in args.seeds:
                    run_idx = completed + skipped + failed + 1
                    logger.info(f"\n=======================================================")
                    logger.info(f"[{run_idx}/{total_runs}] Dataset={d} | Method={m} | Condition={c} | Seed={s}")
                    logger.info(f"=======================================================")
                    try:
                        run_dir = run_experiment(
                            dataset=d,
                            method=m,
                            seed=s,
                            condition=c,
                            rounds=args.rounds,
                            adversary_fraction=args.adversary_fraction,
                            runs_dir=args.runs_dir,
                            device_str=args.device,
                            force=args.force,
                        )
                        completed += 1
                    except Exception as e:
                        logger.error(f"Run failed for {d} {m} {c} seed {s}: {e}", exc_info=True)
                        failed += 1

    elapsed = time.perf_counter() - start_matrix_time
    logger.info(f"\n=== Matrix Execution Completed in {elapsed/3600:.2f} hours ===")
    logger.info(f"Completed: {completed} | Failed: {failed}")


if __name__ == "__main__":
    main()
