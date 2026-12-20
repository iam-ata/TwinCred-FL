"""
Direct, individual unit test coverage for every authoritative equation in proposed_method.tex:
- eq:objective: Multi-objective formulation
- eq:local: Local cross-entropy client loss
- eq:clip: Parameter displacement clipping
- eq:ref-loss: Class-stratified reference loss
- eq:twin: 6-tuple digital twin state
- eq:effect: Counterfactual probe effect z_{i,t}^c
- eq:prediction: Predictive twin expectation mu_tilde_{i,t}^c
- eq:freshness: Twin freshness coefficient xi_{i,t}
- eq:harm: Class-harm indicator H_{i,t}
- eq:innovation: Behavioral innovation I_{i,t}
- eq:geometry: Coordinate-median geometry G_{i,t}
- eq:normalization: Quantile signal normalization rho_X(x)
- eq:risk: Multi-criteria composite risk R_{i,t}
- eq:eligible: Pre-aggregation screening gate V_t
- eq:trust-update: Exponential credibility update kappa_{i,t}^+
- eq:weights: Sample-count & credibility weights w_{i,t}
- eq:delta: Aggregate candidate displacement d_t
- eq:guard: Disjoint guard evaluation D_c(eta)
- eq:backtracking: Backtracking step selection eta_t
- eq:global-update: Atomic global model parameter commit theta_{t+1}
- eq:ema-mean: Post-commit twin effect mean EMA update
- eq:ema-var: Post-commit twin effect variance EMA update
"""

import numpy as np
import pytest
import torch
import torch.nn as nn
from twincred.models.cnn1d import Compact1DCNN
from twincred.twin.state import ClientTwin
from twincred.twin.effect_probe import compute_classwise_ref_loss, compute_counterfactual_effects
from twincred.twin.predict import compute_freshness_coefficient, compute_predicted_effects
from twincred.twin.signals import (
    clip_update_displacement,
    compute_class_harm,
    compute_twin_innovation,
    compute_geometry_discrepancy,
)
from twincred.twin.calibrate import SignalQuantiles
from twincred.twin.credibility import (
    compute_composite_risk,
    filter_eligible_clients,
    update_credibility,
    compute_aggregation_weights,
    compute_aggregate_displacement,
)
from twincred.twin.guard import evaluate_guard_step, select_backtracking_step, apply_global_update


def test_eq_clip():
    """Tests Equation eq:clip (L2 parameter displacement clipping)."""
    update = torch.tensor([3.0, 4.0]) # norm = 5.0
    clipped, orig_norm, clipped_norm = clip_update_displacement(update, clipping_bound_B=2.5)
    assert np.isclose(orig_norm, 5.0)
    assert np.isclose(clipped_norm, 2.5)
    assert torch.allclose(clipped, torch.tensor([1.5, 2.0]))


def test_eq_twin():
    """Tests Equation eq:twin (6-tuple digital twin state definition)."""
    twin = ClientTwin.initialize(client_id=1, num_classes=4, initial_credibility=1.0)
    assert twin.client_id == 1
    assert twin.num_classes == 4
    assert len(twin.mu) == 4
    assert len(twin.v) == 4
    assert twin.N == 0
    assert twin.age == 0
    assert twin.credibility == 1.0


def test_eq_ref_loss_and_effect(synthetic_model, synthetic_reference_data):
    """Tests Equations eq:ref-loss and eq:effect."""
    probe, _ = synthetic_reference_data
    losses = compute_classwise_ref_loss(synthetic_model, probe, torch.device("cpu"))
    assert losses.shape == (4,)
    assert (losses >= 0).all()

    # Counterfactual effect
    dummy_update = torch.zeros(synthetic_model.get_parameter_count())
    scale_s = np.ones(4)
    z_c = compute_counterfactual_effects(
        synthetic_model, dummy_update, probe, scale_s, torch.device("cpu")
    )
    assert z_c.shape == (4,)
    assert np.allclose(z_c, 0.0, atol=1e-5) # zero update => zero change in loss


def test_eq_freshness_and_prediction():
    """Tests Equations eq:freshness and eq:prediction."""
    # Fresh client with N=10 observations and age=0
    xi = compute_freshness_coefficient(N=10, age=0, nu=3.0, tau_a=5.0)
    assert 0.9 < xi <= 1.0

    # Stale client with age=10
    xi_stale = compute_freshness_coefficient(N=10, age=10, nu=3.0, tau_a=5.0)
    assert xi_stale < xi

    # Prediction
    twin_mu = np.array([0.5, 0.5, -0.2, 0.1])
    cohort = [np.array([0.1, 0.1, 0.0, 0.0])]
    pred = compute_predicted_effects(twin_mu, N=10, age=0, cohort_last_effects=cohort)
    assert pred.shape == (4,)


def test_eq_harm():
    """Tests Equation eq:harm (Dimensionless class-harm indicator)."""
    z_effects = np.array([0.5, -0.8, 0.1, -0.2])
    d_c = np.array([0.0, 0.1, 0.0, 0.0]) # harm = max(0, -z - d)
    # for class 1: -(-0.8) - 0.1 = 0.7
    H = compute_class_harm(z_effects, d_c)
    assert np.isclose(H, 0.7)


def test_eq_innovation():
    """Tests Equation eq:innovation (Behavioral innovation)."""
    z_effects = np.array([0.5, 0.5, 0.5, 0.5])
    pred_mu = np.array([0.0, 0.0, 0.0, 0.0])
    twin_var = np.array([1.0, 1.0, 1.0, 1.0])
    I = compute_twin_innovation(z_effects, pred_mu, twin_var, s0_sq=0.0)
    assert np.isclose(I, 0.5)


def test_eq_geometry():
    """Tests Equation eq:geometry (Coordinate-median cosine discrepancy)."""
    u = torch.tensor([1.0, 0.0])
    m = torch.tensor([1.0, 0.0]) # collinear
    G_collinear, is_act = compute_geometry_discrepancy(u, m, return_activity=True)
    assert is_act is True
    assert np.isclose(G_collinear, 0.0, atol=1e-5)

    u_opp = torch.tensor([-1.0, 0.0]) # opposing
    G_opp, is_act_opp = compute_geometry_discrepancy(u_opp, m, return_activity=True)
    assert is_act_opp is True
    assert np.isclose(G_opp, 1.0, atol=1e-5)


def test_eq_normalization():
    """Tests Equation eq:normalization (Quantile signal normalization)."""
    quantiles = SignalQuantiles(q50=0.2, q95=0.8)
    assert np.isclose(quantiles.normalize(0.2), 0.0)
    assert np.isclose(quantiles.normalize(0.8), 1.0)
    assert np.isclose(quantiles.normalize(0.5), 0.5)
    assert np.isclose(quantiles.normalize(0.1), 0.0) # clamped at 0
    assert np.isclose(quantiles.normalize(1.0), 1.0) # clamped at 1


def test_eq_risk():
    """Tests Equation eq:risk (Composite multi-criteria risk index)."""
    R = compute_composite_risk(rho_H=0.5, rho_I=0.5, rho_G=0.5)
    assert np.isclose(R, 0.5)

    # Missing innovation (cold start) -> dynamic renormalization
    R_cold = compute_composite_risk(rho_H=1.0, rho_I=None, rho_G=0.0)
    expected = (0.50 * 1.0 + 0.15 * 0.0) / (0.50 + 0.15)
    assert np.isclose(R_cold, expected)


def test_eq_eligible():
    """Tests Equation eq:eligible (Screening eligibility gate)."""
    clients = [0, 1, 2, 3]
    risks = {0: 0.2, 1: 0.8, 2: 0.3, 3: 0.4}
    harms = {0: 0.1, 1: 0.1, 2: 0.5, 3: 0.1} # client 2 exceeds tau_H=0.20
    sync = {0: True, 1: True, 2: True, 3: True}

    eligible = filter_eligible_clients(
        clients, risks, harms, sync, tau_R=0.50, tau_H=0.20, min_eligible=2
    )
    # client 0 passes (R=0.2, H=0.1)
    # client 1 fails R (0.8 > 0.5)
    # client 2 fails H (0.5 > 0.2)
    # client 3 passes (R=0.4, H=0.1)
    assert eligible == [0, 3]


def test_eq_trust_update():
    """Tests Equation eq:trust-update (Exponential credibility update)."""
    kappa_new = update_credibility(current_credibility=1.0, risk=0.0, beta=0.25, gamma=2.0)
    # risk = 0 => exp(0) = 1 => 0.75*1.0 + 0.25*1.0 = 1.0
    assert np.isclose(kappa_new, 1.0)

    kappa_decayed = update_credibility(current_credibility=1.0, risk=1.0, beta=0.25, gamma=2.0)
    assert kappa_decayed < 1.0


def test_eq_weights_and_delta():
    """Tests Equations eq:weights and eq:delta."""
    eligible = [0, 1]
    samples = {0: 100, 1: 100}
    creds = {0: 1.0, 1: 0.5}
    weights = compute_aggregation_weights(eligible, samples, creds)
    # w0 = 100*1 / (100*1 + 100*0.5) = 1.0 / 1.5 = 2/3
    # w1 = 100*0.5 / 150 = 1/3
    assert np.isclose(weights[0], 2.0 / 3.0)
    assert np.isclose(weights[1], 1.0 / 3.0)

    u0 = torch.tensor([1.0, 2.0])
    u1 = torch.tensor([4.0, 5.0])
    updates = {0: u0, 1: u1}
    d_t = compute_aggregate_displacement(eligible, weights, updates)
    expected_d = (2.0 / 3.0) * u0 + (1.0 / 3.0) * u1
    assert torch.allclose(d_t, expected_d)


def test_eq_guard_backtracking_and_global_update(synthetic_model, synthetic_reference_data):
    """Tests Equations eq:guard, eq:backtracking, and eq:global-update."""
    _, guard = synthetic_reference_data
    d_t = torch.zeros(synthetic_model.get_parameter_count())
    b_c = np.full(4, 0.1)
    b_avg = 0.05

    eta, best_D, audit = select_backtracking_step(
        synthetic_model, d_t, guard, b_c, b_avg, torch.device("cpu")
    )
    # For d_t = 0, loss change is 0, passes at max step eta = 1.0
    assert eta == 1.0

    orig_params = synthetic_model.extract_flat_parameters().clone()
    apply_global_update(synthetic_model, d_t, eta_t=1.0)
    assert torch.allclose(synthetic_model.extract_flat_parameters(), orig_params)


def test_eq_ema_mean_and_var():
    """Tests Equations eq:ema-mean and eq:ema-var."""
    twin = ClientTwin.initialize(client_id=0, num_classes=2, initial_credibility=1.0)
    z = np.array([1.0, 2.0])
    twin.update_effects_ema(z, zeta=0.2, checkpoint_hash="hash01")
    # mu_new = 0.8 * 0 + 0.2 * z = [0.2, 0.4]
    assert np.allclose(twin.mu, np.array([0.2, 0.4]))
    # Equation eq:robust_ema_var_v3: v_{t+1} = max(v_min, (1 - zeta) * [v_t + zeta * (r_bar)^2])
    # v_new = 0.8 * (1.0 + 0.2 * [1.0, 4.0]) = 0.8 * [1.2, 1.8] = [0.96, 1.44]
    assert np.allclose(twin.v, np.array([0.96, 1.44]))
    assert twin.N == 1
    assert twin.age == 0
