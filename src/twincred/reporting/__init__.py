"""Reporting and artifact generation module for TwinCred-FL."""

from twincred.reporting.export_metrics import (
    export_classification_metrics,
    export_screening_round_metrics,
    export_twin_effects,
    export_guard_records,
    export_overhead_records,
)
from twincred.reporting.latex_tables import (
    generate_clean_results_latex,
    generate_attacked_results_latex,
)
from twincred.reporting.plots import plot_clean_results
from twincred.reporting.verify_artifacts import verify_run_directory, REQUIRED_OUTPUT_FILES

__all__ = [
    "export_classification_metrics",
    "export_screening_round_metrics",
    "export_twin_effects",
    "export_guard_records",
    "export_overhead_records",
    "generate_clean_results_latex",
    "generate_attacked_results_latex",
    "plot_clean_results",
    "verify_run_directory",
    "REQUIRED_OUTPUT_FILES",
]
