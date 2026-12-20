"""
TwinCred-FL Server Coordinator implementing the complete atomic round sequence.
Authoritative sequence:
1. Verify protocol envelope and finite values. Log protocol invalidity separately from poison screening.
2. Global parameter displacement clipping (eq:clip_v3).
3. Coordinate-median geometry computation with no-op activity check (eq:geometry_v3).
4. Counterfactual probe scoring and directional conflict (eq:effect_v3, eq:directional_v3).
5. Twin prediction and freshness (eq:prediction_v3, eq:freshness_v3).
6. Sparse-plus-tail innovation and harm signals (eq:innovation_v3, eq:harm_v3).
7. Robust empirical normalization (eq:normalize_v3) and composite risk (eq:risk_v3).
8. Screening gate V_t without fail-open fallback (eq:eligible_v3).
9. Tentative credibility update (eq:trust_update_v3).
10. Credibility-weighted aggregation d_t (eq:weights_v3, eq:aggregate_v3).
11. Disjoint guard evaluation with simultaneous uncertainty bound and backtracking line search (eq:guard_delta_v3, eq:guard_class_v3).
12. Atomic commit on pass (eq:global_update_v3, eq:robust_ema_mean_v3, eq:robust_ema_var_v3); atomic rollback on rejection!
"""

import time
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch
from twincred.fl.interfaces import ClientUpdate, IFLMethod, RoundResult
from twincred.models.base import BaseIDSModel
from twincred.twin.state import TwinRegistry
from twincred.twin.calibrate import CalibrationProfile
from twincred.twin.effect_probe import (
    compute_counterfactual_effects,
    compute_classwise_gradients,
)
from twincred.twin.predict import compute_predicted_effects
from twincred.twin.signals import (
    clip_update_displacement,
    compute_directional_conflict,
    compute_class_harm,
    compute_twin_innovation,
    compute_geometry_discrepancy,
)
from twincred.twin.credibility import (
    compute_composite_risk,
    filter_eligible_clients,
    update_credibility,
    compute_aggregation_weights,
    compute_aggregate_displacement,
)
from twincred.twin.guard import (
    select_backtracking_step,
    apply_global_update,
)
from twincred.utils.hashing import hash_state_dict
from twincred.utils.errors import ErrorCode, FailClosedError


class TwinCredCoordinator(IFLMethod):
    """TwinCred-FL proposed method coordinator."""

    def __init__(
        self,
        twin_registry: TwinRegistry,
        calibration: CalibrationProfile,
        reference_probe: Dict[int, torch.Tensor],
        reference_guard: Dict[int, torch.Tensor],
        min_eligible: int = 3,
        beta: float = 0.25,
        gamma: float = 2.0,
        zeta: float = 0.20,
        kappa_min: float = 0.01,
        lambda_H: float = 0.50,
        lambda_I: float = 0.35,
        lambda_G: float = 0.15,
        frozen_history: bool = False, # Ablation A4
        neutral_prior: bool = False,  # Ablation A1
        equal_weights: bool = False,  # Ablation A2
        disable_guard: bool = False,  # Ablation A3
        median_only_innovation: bool = False, # Ablation A7
        unclipped_ema: bool = False, # Ablation A8
        disable_directional_conflict: bool = False, # Ablation A9
        use_heuristic_thresholds: bool = False, # Ablation A10
    ):
        self.registry = twin_registry
        self.calib = calibration
        self.ref_probe = reference_probe
        self.ref_guard = reference_guard
        self.min_eligible = min_eligible
        self.beta = beta
        self.gamma = gamma
        self.zeta = zeta
        self.kappa_min = kappa_min
        self.lambda_H = lambda_H
        self.lambda_I = lambda_I
        self.lambda_G = lambda_G

        # Ablation flags
        self.frozen_history = frozen_history
        self.neutral_prior = neutral_prior
        self.equal_weights = equal_weights
        self.disable_guard = disable_guard
        self.median_only_innovation = median_only_innovation
        self.unclipped_ema = unclipped_ema
        self.disable_directional_conflict = disable_directional_conflict
        self.use_heuristic_thresholds = use_heuristic_thresholds

        # State tracking
        self._last_accepted_effects: List[np.ndarray] = []

    @property
    def method_name(self) -> str:
        return "TwinCred-FL"

    def aggregate_round(
        self,
        global_model: BaseIDSModel,
        client_updates: List[ClientUpdate],
        round_idx: int,
        device: torch.device,
        **kwargs,
    ) -> RoundResult:
        start_time = time.perf_counter()

        current_model_hash = hash_state_dict(global_model.state_dict())
        num_params = global_model.get_parameter_count()
        selected_ids = [u.client_id for u in client_updates]

        # Step 0: Fail-closed reference check
        for c in range(global_model.num_classes):
            if c not in self.ref_probe or self.ref_probe[c].shape[0] == 0:
                overhead = time.perf_counter() - start_time
                return RoundResult(
                    round_idx=round_idx,
                    method_name=self.method_name,
                    selected_clients=selected_ids,
                    protocol_valid_clients=[],
                    protocol_invalid_clients=selected_ids,
                    protocol_rejection_reasons={cid: f"Server reference probe missing class {c}" for cid in selected_ids},
                    eligible_clients=[],
                    poison_rejected_clients=[],
                    guard_accepted=False,
                    selected_eta=None,
                    round_duration_sec=overhead,
                    server_overhead_sec=overhead,
                    round_metrics={"skip_reason": f"missing_reference_class_{c}"},
                )
            if c not in self.ref_guard or self.ref_guard[c].shape[0] == 0:
                overhead = time.perf_counter() - start_time
                return RoundResult(
                    round_idx=round_idx,
                    method_name=self.method_name,
                    selected_clients=selected_ids,
                    protocol_valid_clients=[],
                    protocol_invalid_clients=selected_ids,
                    protocol_rejection_reasons={cid: f"Server reference guard missing class {c}" for cid in selected_ids},
                    eligible_clients=[],
                    poison_rejected_clients=[],
                    guard_accepted=False,
                    selected_eta=None,
                    round_duration_sec=overhead,
                    server_overhead_sec=overhead,
                    round_metrics={"skip_reason": f"missing_reference_class_{c}"},
                )

        # Step 1: Envelope validation (Log protocol invalidity SEPARATELY from poison screening)
        protocol_valid = []
        protocol_invalid = []
        protocol_reasons = {}
        sample_counts = {}
        valid_updates = {}

        seen_ids = set()
        for u in client_updates:
            if u.client_id in seen_ids:
                protocol_invalid.append(u.client_id)
                protocol_reasons[u.client_id] = "duplicate_client_id_in_round"
                continue
            seen_ids.add(u.client_id)

            is_valid, reason = u.validate_envelope(
                current_round=round_idx,
                expected_model_hash=current_model_hash,
                expected_num_params=num_params,
            )
            if is_valid:
                protocol_valid.append(u.client_id)
                valid_updates[u.client_id] = u.update_tensor
                sample_counts[u.client_id] = u.num_samples
            else:
                protocol_invalid.append(u.client_id)
                protocol_reasons[u.client_id] = reason

        if len(protocol_valid) < self.min_eligible:
            overhead = time.perf_counter() - start_time
            return RoundResult(
                round_idx=round_idx,
                method_name=self.method_name,
                selected_clients=selected_ids,
                protocol_valid_clients=protocol_valid,
                protocol_invalid_clients=protocol_invalid,
                protocol_rejection_reasons=protocol_reasons,
                eligible_clients=[],
                poison_rejected_clients=[],
                guard_accepted=False,
                selected_eta=None,
                round_duration_sec=overhead,
                server_overhead_sec=overhead,
                round_metrics={"skip_reason": "insufficient_protocol_valid_clients"},
            )

        # Step 2: Global parameter displacement clipping (Equation eq:clip_v3)
        clipped_updates = {}
        clipping_audit = {}
        for cid, u in valid_updates.items():
            clipped, orig_norm, clipped_norm = clip_update_displacement(u, self.calib.clipping_bound_B)
            clipped_updates[cid] = clipped
            clipping_audit[cid] = {"orig_norm": orig_norm, "clipped_norm": clipped_norm}

        # Step 3: Coordinate median vector m_t and geometry G_{i,t} with activity check (Equation eq:geometry_v3)
        stacked_updates = torch.stack(list(clipped_updates.values()), dim=0) # [M, P]
        cohort_median = torch.median(stacked_updates, dim=0).values

        geometries = {}
        activity_status = {}
        for cid, u_bar in clipped_updates.items():
            g_val, is_act = compute_geometry_discrepancy(u_bar, cohort_median, return_activity=True)
            geometries[cid] = g_val
            activity_status[cid] = is_act

        # Step 4: Precompute class gradients for directional conflict
        class_grads = compute_classwise_gradients(global_model, self.ref_probe, device)

        # Step 5: Counterfactual probe scoring and twin prediction (Equations eq:effect_v3, eq:prediction_v3)
        effects = {}
        harms = {}
        innovations = {}
        risks = {}
        sync_status = {}

        # Snapshot twin registry before tentative evaluation
        self.registry.create_snapshot()

        for cid in clipped_updates:
            twin = self.registry.get_twin(cid)

            # Counterfactual probe effect (Equation eq:effect_v3)
            z_c = compute_counterfactual_effects(
                global_model=global_model,
                clipped_update=clipped_updates[cid],
                reference_probe=self.ref_probe,
                scale_s=self.calib.scale_s,
                device=device,
            )
            effects[cid] = z_c

            # Directional conflict across classes (Equation eq:directional_v3)
            if self.disable_directional_conflict:
                dir_conflicts = None
            else:
                dir_conflicts = np.array([
                    compute_directional_conflict(class_grads[c], clipped_updates[cid])
                    if c in class_grads else 0.0
                    for c in range(global_model.num_classes)
                ], dtype=np.float64)

            # Harm signal H_{i,t} (Equation eq:harm_v3)
            H_i = compute_class_harm(
                z_c,
                self.calib.harm_allowance_d,
                directional_conflicts=dir_conflicts,
            )
            harms[cid] = H_i

            # Prediction mu_tilde and innovation I_{i,t} (Equations eq:prediction_v3, eq:innovation_v3)
            if self.neutral_prior:
                # Ablation A1: neutral prior
                pred_mu = np.zeros(global_model.num_classes, dtype=np.float64)
                I_i = compute_twin_innovation(
                    z_c, pred_mu, twin.v, use_median_only=self.median_only_innovation
                )
            elif twin.is_cold_start(n_min=3):
                # Cold start: missing innovation
                I_i = None
            else:
                pred_mu = compute_predicted_effects(
                    twin_mu=twin.mu,
                    N=twin.N,
                    age=twin.age,
                    cohort_last_effects=self._last_accepted_effects,
                )
                I_i = compute_twin_innovation(
                    z_c, pred_mu, twin.v, use_median_only=self.median_only_innovation
                )

            innovations[cid] = I_i

            # Normalization (Equation eq:normalize_v3)
            rho_H = self.calib.quantiles_H.normalize(H_i)
            rho_I = self.calib.quantiles_I.normalize(I_i) if I_i is not None else None
            rho_G = self.calib.quantiles_G.normalize(geometries[cid])

            # Composite Risk R_{i,t} (Equation eq:risk_v3)
            R_i = compute_composite_risk(
                rho_H=rho_H,
                rho_I=rho_I,
                rho_G=rho_G,
                lambda_H=self.lambda_H,
                lambda_I=self.lambda_I,
                lambda_G=self.lambda_G,
            )
            risks[cid] = R_i
            sync_status[cid] = True

        # Step 8: Pre-aggregation screening gate V_t (Equation eq:eligible_v3)
        # Only active and protocol-valid clients considered
        active_valid = [cid for cid in protocol_valid if activity_status.get(cid, True)]

        tau_R_val = 0.60 if self.use_heuristic_thresholds else self.calib.tau_R
        tau_H_val = 0.50 if self.use_heuristic_thresholds else self.calib.tau_H

        eligible_ids = filter_eligible_clients(
            client_ids=active_valid,
            risks=risks,
            harms=harms,
            sync_status=sync_status,
            tau_R=tau_R_val,
            tau_H=tau_H_val,
            min_eligible=self.min_eligible,
        )

        poison_rejected = [cid for cid in protocol_valid if cid not in eligible_ids]

        if len(eligible_ids) < self.min_eligible:
            # Screening rejected too many clients -> Rollback tentative state and skip round
            self.registry.rollback()
            overhead = time.perf_counter() - start_time
            return RoundResult(
                round_idx=round_idx,
                method_name=self.method_name,
                selected_clients=selected_ids,
                protocol_valid_clients=protocol_valid,
                protocol_invalid_clients=protocol_invalid,
                protocol_rejection_reasons=protocol_reasons,
                eligible_clients=eligible_ids,
                poison_rejected_clients=poison_rejected,
                guard_accepted=False,
                selected_eta=None,
                round_duration_sec=overhead,
                server_overhead_sec=overhead,
                client_risks=risks,
                client_harms=harms,
                client_innovations=innovations,
                round_metrics={
                    "status": "skipped",
                    "skip_reason": "insufficient_eligible_clients",
                    "risks": risks,
                    "harms": harms,
                    "innovations": innovations,
                },
            )

        # Step 9: Tentative credibility updates (Equation eq:trust_update_v3)
        tentative_creds = {}
        for cid in eligible_ids:
            twin = self.registry.get_twin(cid)
            tentative_creds[cid] = update_credibility(
                current_credibility=twin.credibility,
                risk=risks[cid],
                beta=self.beta,
                gamma=self.gamma,
                kappa_min=self.kappa_min,
            )

        # Step 10: Aggregation weights and candidate displacement d_t (Equations eq:weights_v3, eq:aggregate_v3)
        if self.equal_weights:
            # Ablation A2: equal weights
            uniform = 1.0 / len(eligible_ids)
            weights = {cid: uniform for cid in eligible_ids}
        else:
            weights = compute_aggregation_weights(
                eligible_ids=eligible_ids,
                sample_counts=sample_counts,
                credibilities=tentative_creds,
                kappa_min=self.kappa_min,
            )

        d_t = compute_aggregate_displacement(eligible_ids, weights, clipped_updates)

        # Step 11: Guard evaluation & backtracking line search (Equations eq:guard_delta_v3, eq:guard_class_v3)
        if self.disable_guard:
            # Ablation A3: disable guard
            selected_eta = 1.0
            guard_passed = True
            guard_audit = {"ablation_A3_disabled_guard": True}
        else:
            b_c = self.calib.b_c if self.calib.b_c is not None else np.full(global_model.num_classes, 0.10)
            selected_eta, best_D_c, guard_audit = select_backtracking_step(
                global_model=global_model,
                aggregate_d_t=d_t,
                reference_guard=self.ref_guard,
                b_c=b_c,
                b_avg=self.calib.b_avg,
                device=device,
            )
            guard_passed = selected_eta is not None

        # Step 12: Atomic commit or rollback
        if guard_passed and selected_eta is not None:
            # Apply global update (Equation eq:global_update_v3)
            apply_global_update(global_model, d_t, selected_eta)
            ckpt_hash = hash_state_dict(global_model.state_dict())

            # Commit twin states and credibility
            for cid in eligible_ids:
                twin = self.registry.get_twin(cid)
                twin.credibility = tentative_creds[cid]
                if not (self.frozen_history and not twin.is_cold_start()):
                    # Ablation A4: freeze history after warm-up
                    twin.update_effects_ema(
                        effects[cid],
                        zeta=self.zeta,
                        checkpoint_hash=ckpt_hash,
                        use_clipped_residual=(not self.unclipped_ema),
                    )

            # Age non-participating twins
            for cid in range(self.registry.num_clients):
                if cid not in eligible_ids:
                    self.registry.get_twin(cid).increment_age()

            self._last_accepted_effects = [effects[cid] for cid in eligible_ids]
            self.registry.commit()

            overhead = time.perf_counter() - start_time
            return RoundResult(
                round_idx=round_idx,
                method_name=self.method_name,
                selected_clients=selected_ids,
                protocol_valid_clients=protocol_valid,
                protocol_invalid_clients=protocol_invalid,
                protocol_rejection_reasons=protocol_reasons,
                eligible_clients=eligible_ids,
                poison_rejected_clients=poison_rejected,
                guard_accepted=True,
                selected_eta=selected_eta,
                round_duration_sec=overhead,
                server_overhead_sec=overhead,
                client_risks=risks,
                client_harms=harms,
                client_innovations=innovations,
                client_weights=weights,
                clipping_audit=clipping_audit,
                guard_audit=guard_audit,
                round_metrics={
                    "status": "committed",
                    "selected_eta": selected_eta,
                    "risks": risks,
                    "harms": harms,
                    "innovations": innovations,
                    "weights": weights,
                    "clipping_audit": clipping_audit,
                    "guard_audit": guard_audit,
                },
            )
        else:
            # Guard rejected all candidate step sizes -> Rollback!
            self.registry.rollback()
            # Age all twins since round did not produce a verified commit
            for cid in range(self.registry.num_clients):
                self.registry.get_twin(cid).increment_age()

            overhead = time.perf_counter() - start_time
            return RoundResult(
                round_idx=round_idx,
                method_name=self.method_name,
                selected_clients=selected_ids,
                protocol_valid_clients=protocol_valid,
                protocol_invalid_clients=protocol_invalid,
                protocol_rejection_reasons=protocol_reasons,
                eligible_clients=eligible_ids,
                poison_rejected_clients=poison_rejected,
                guard_accepted=False,
                selected_eta=None,
                round_duration_sec=overhead,
                server_overhead_sec=overhead,
                client_risks=risks,
                client_harms=harms,
                client_innovations=innovations,
                clipping_audit=clipping_audit,
                guard_audit=guard_audit,
                round_metrics={
                    "status": "skipped",
                    "skip_reason": "guard_rejected_all_steps",
                    "risks": risks,
                    "harms": harms,
                    "innovations": innovations,
                    "clipping_audit": clipping_audit,
                    "guard_audit": guard_audit,
                },
            )
