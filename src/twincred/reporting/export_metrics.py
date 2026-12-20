"""
Artifact exporter generating authoritative CSV files required by Section 11 of
IMPLEMENTATION_INSTRUCTIONS.md.
"""

from pathlib import Path
from typing import Any, Dict, List
import pandas as pd


def export_classification_metrics(records: List[Dict[str, Any]], output_path: Path) -> None:
    """Exports classification_seed_metrics.csv."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)


def export_screening_round_metrics(records: List[Dict[str, Any]], output_path: Path) -> None:
    """Exports client_screening_round.csv."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)


def export_twin_effects(records: List[Dict[str, Any]], output_path: Path) -> None:
    """Exports twin_effects.csv."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)


def export_guard_records(records: List[Dict[str, Any]], output_path: Path) -> None:
    """Exports guard_round.csv."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)


def export_overhead_records(records: List[Dict[str, Any]], output_path: Path) -> None:
    """Exports overhead_round.csv."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(records)
    df.to_csv(output_path, index=False)
