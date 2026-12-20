"""
Pre-submission automated verification script for TwinCred-FL artifacts.
"""

import argparse
from pathlib import Path
from twincred.reporting.verify_artifacts import verify_run_directory
from twincred.utils.logging import get_logger

logger = get_logger("verify_outputs")


def main():
    parser = argparse.ArgumentParser(description="Verify experiment outputs against reproducibility criteria.")
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    is_valid, errors = verify_run_directory(args.runs_dir)
    if is_valid:
        logger.info("All output artifacts PASS verification!")
    else:
        logger.error(f"Verification failed with {len(errors)} issues:")
        for err in errors:
            logger.error(f"  - {err}")


if __name__ == "__main__":
    main()
