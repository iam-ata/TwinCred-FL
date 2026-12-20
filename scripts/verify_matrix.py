"""
Matrix verification script.
Checks that all required runs in the experimental matrix exist, are complete,
and pass artifact and numerical verification.
"""

import argparse
from pathlib import Path
import sys
from typing import List, Tuple
# Ensure scripts and src are on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from verify_run import verify_run_directory
from twincred.utils.logging import get_logger

logger = get_logger("verify_matrix")

DATASETS = ["ciciot2023", "edge_iiotset"]
METHODS = ["FedAvg", "TrimmedMean", "TrustFed-IDS-adapted", "FL-TWIN-adapted", "TwinCred-FL"]
CONDITIONS = ["clean", "sign_flip", "gaussian_noise", "label_flip", "model_replacement"]
SEEDS = [7, 11, 17, 23, 31, 37, 41, 43, 47, 53]


def verify_matrix(
    runs_dir: Path,
    datasets: List[str] = None,
    methods: List[str] = None,
    conditions: List[str] = None,
    seeds: List[int] = None,
) -> Tuple[int, int, List[str]]:
    datasets = datasets or DATASETS
    methods = methods or METHODS
    conditions = conditions or CONDITIONS
    seeds = seeds or SEEDS

    total_expected = len(datasets) * len(methods) * len(conditions) * len(seeds)
    logger.info(f"Verifying matrix in {runs_dir}: Expected {total_expected} runs...")

    passed = 0
    missing = []
    failed = []

    for d in datasets:
        for m in methods:
            for c in conditions:
                for s in seeds:
                    run_prefix = f"{d}__{m}__{c}__seed-{s}"
                    # Find matching directory
                    matches = list(runs_dir.glob(f"{run_prefix}*"))
                    if not matches:
                        missing.append(run_prefix)
                        continue
                    
                    run_path = matches[0]
                    if verify_run_directory(run_path):
                        passed += 1
                    else:
                        failed.append(run_path.name)

    logger.info(f"Verification summary: {passed}/{total_expected} passed. Missing: {len(missing)}, Failed: {len(failed)}")
    return passed, total_expected, missing + failed


def main():
    parser = argparse.ArgumentParser(description="Verify full experiment matrix.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/v2_refined"))
    args = parser.parse_args()

    passed, total, issues = verify_matrix(args.runs_dir)
    if issues:
        logger.warning(f"Issues found ({len(issues)}): {issues[:10]}")
    sys.exit(0 if passed == total else 1)


if __name__ == "__main__":
    main()
