"""Digital Twin and Credibility module for TwinCred-FL."""

from twincred.twin.state import ClientTwin, TwinRegistry
from twincred.twin.effect_probe import compute_classwise_ref_loss, compute_counterfactual_effects
from twincred.twin.predict import compute_freshness_coefficient, compute_predicted_effects
from twincred.twin.signals import (
    clip_update_displacement,
    compute_class_harm,
    compute_twin_innovation,
    compute_geometry_discrepancy,
)
from twincred.twin.calibrate import SignalQuantiles, CalibrationProfile
from twincred.twin.credibility import (
    compute_composite_risk,
    filter_eligible_clients,
    update_credibility,
    compute_aggregation_weights,
    compute_aggregate_displacement,
)
from twincred.twin.guard import (
    GUARD_STEPS,
    evaluate_guard_step,
    select_backtracking_step,
    apply_global_update,
)

__all__ = [
    "ClientTwin",
    "TwinRegistry",
    "compute_classwise_ref_loss",
    "compute_counterfactual_effects",
    "compute_freshness_coefficient",
    "compute_predicted_effects",
    "clip_update_displacement",
    "compute_class_harm",
    "compute_twin_innovation",
    "compute_geometry_discrepancy",
    "SignalQuantiles",
    "CalibrationProfile",
    "compute_composite_risk",
    "filter_eligible_clients",
    "update_credibility",
    "compute_aggregation_weights",
    "compute_aggregate_displacement",
    "GUARD_STEPS",
    "evaluate_guard_step",
    "select_backtracking_step",
    "apply_global_update",
]
