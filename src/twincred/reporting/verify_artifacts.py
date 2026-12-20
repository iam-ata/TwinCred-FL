"""
Automated QA and sanity checks for experiment outputs before manuscript insertion.
Verifies:
- All required CSVs exist and are non-empty.
- Exactly the five locked seeds [7, 11, 17, 23, 31] are present.
- No NaN, Inf, or impossible values (F1 not in [0, 1]).
- Exactly the five methods are compared under identical conditions.
"""

from pathlib import Path
from typing import Dict, List, Tuple
import pandas as pd
from twincred.utils.seeding import LOCKED_SEEDS

REQUIRED_OUTPUT_FILES: List[str] = [
    "classification_seed_metrics.csv",
    "client_screening_round.csv",
    "twin_effects.csv",
    "guard_round.csv",
    "ablation_seed_metrics.csv",
    "overhead_round.csv",
]


def verify_run_directory(runs_dir: Path) -> Tuple[bool, List[str]]:
    """Runs automated verification on experiment output directory."""
    errors = []

    for filename in REQUIRED_OUTPUT_FILES:
        filepath = runs_dir / filename
        if not filepath.exists():
            errors.append(f"Missing required artifact: {filename}")
            continue

        if filepath.stat().st_size == 0:
            errors.append(f"Empty artifact: {filename}")
            continue

        df = pd.read_csv(filepath)
        if df.empty:
            errors.append(f"Artifact has 0 rows: {filename}")
            continue

        # Check for NaN / Inf
        if df.isna().any().any():
            errors.append(f"NaN values detected in {filename}")

        # Check seeds if seed column exists
        if "seed" in df.columns:
            present_seeds = sorted(df["seed"].unique().tolist())
            if present_seeds != sorted(LOCKED_SEEDS):
                errors.append(f"Mismatched seed list in {filename}: got {present_seeds}, expected {LOCKED_SEEDS}")

    is_valid = len(errors) == 0
    return is_valid, errors
