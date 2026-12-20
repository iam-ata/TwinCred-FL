# TwinCred-FL: Digital Twin-Guided Credibility-Aware Federated Learning

Authoritative canonical implementation of **TwinCred-FL** (*Digital Twin-Guided Credibility-Aware Federated Learning for Robust Intrusion Detection in Cloud–IoT Networks*), developed strictly according to `UPDATE.md` (v3.0) and the IEEE Internet of Things Journal manuscript.

---

## 1. Directory Structure

```text
TwinCred_FL_v3.0/
├── src/twincred/                 # Canonical modular implementation
│   ├── datasets/                 # Ingestion, schema contracts, leakage-free splits
│   ├── models/                   # Compact1DCNN (strictly NO BatchNorm) & BaseIDSModel
│   ├── fl/                       # Client, coordinator, round manager, checkpoints
│   ├── twin/                     # Digital twin state, counterfactual probe, signals, guard
│   ├── baselines/                # FedAvg, TrimmedMean, TrustFed-IDS-adapted, FL-TWIN-adapted
│   ├── attacks/                  # SignFlip, GaussianNoise, LabelFlip, ModelReplacement, Amplification
│   ├── evaluation/               # Benign-FAR, attack-miss, Macro-F1, worst-class recall
│   ├── reporting/                # Artifact export, LaTeX tables, publication plots
│   └── utils/                    # Seeding, hashing, atomic I/O, logging, errors
├── configs/                      # Authoritative experiment configurations
│   ├── base.yaml                 # Core FL parameters (K=10, T=100, Adam 1e-3, alpha=0.3, 10 seeds)
│   ├── ciciot2023.yaml           # CICIoT2023 dataset specifications (8-class taxonomy)
│   ├── edge_iiotset.yaml         # Edge-IIoTset dataset specifications (15-class taxonomy)
│   ├── attacks.yaml              # Adversary attack settings
│   └── ablations.yaml            # Internal ablations A1-A10 specifications
├── scripts/                      # Canonical CLI execution entry points
│   ├── build_splits.py           # Immutable 65/20/15 splits & non-IID partitioning
│   ├── calibrate.py              # Clean-dev quantile and threshold calibration
│   ├── run_single.py             # Canonical single experiment executor
│   ├── run_matrix.py             # Canonical 500-run primary matrix runner
│   ├── run_ablations.py          # Real ablation suite runner (A1 - A10)
│   ├── aggregate_results.py      # Artifact aggregation and publication table generator
│   ├── verify_run.py             # Single-run artifact verifier
│   └── verify_matrix.py          # Matrix completeness and consistency verifier
├── tests/                        # Comprehensive test suite (70 tests passing 100%)
│   ├── unit/                     # Equations, models, twins, baselines, attacks, ablations
│   ├── integration/              # Shared interfaces, coordinator flow
│   ├── regression/               # Seed determinism, checkpoint rollback
│   └── security/                 # Fail-closed invariants, NaN/Inf rejection
├── data/                         # Data directory
│   ├── manifests/                # Dataset provenance, audit CSVs, feature schemas
│   ├── raw/                      # Raw datasets (CICIoT2023 & Edge-IIoTset)
│   └── splits/                   # Immutable seed-specific partitions and calibrations
├── runs/
│   ├── v1_diagnostic/            # Immutable preserved diagnostic v1 matrix outputs
│   └── v2_refined/               # Authoritative v3.0 confirmatory matrix outputs
├── reports/                      # Verified reports and statistical analysis
│   ├── verified_results.md       # Recomputed results from raw artifacts
│   ├── statistical_analysis.md   # Hypothesis testing methodology
│   ├── baseline_fidelity.md      # Comparator adaptation documentation
│   └── failure_log.md            # Screening and guard event logs
├── manuscript/                   # Updated IEEE IoTJ LaTeX source
├── UPDATE.md                     # Authoritative implementation specification
└── README.md                     # This file
```

---

## 2. Complete Equation Traceability Matrix

Every authoritative equation from `TwinCred-FL Manuscript/proposed_method.tex` maps directly to its implementing Python module, corresponding unit test in `tests/unit/test_equations.py`, and resulting output fields:

| LaTeX Label | Mathematical Concept | Implementation Module | Unit Test | Output Artifact & Field |
|---|---|---|---|---|
| `eq:clip_v3` | Global displacement $\ell_2$ clipping bound $B$ | `twincred.twin.signals.clip_update_displacement` | `test_eq_clip` | `orig_norm`, `clipped_norm` in `client_screening_round.csv` |
| `eq:class_loss_v3` | Class-stratified reference loss $L_c$ | `twincred.twin.effect_probe.compute_classwise_ref_loss` | `test_eq_ref_loss` | `base_losses`, `losses` |
| `eq:effect_v3` | Normalized counterfactual probe effect $z_{i,t}^c$ | `twincred.twin.effect_probe.compute_counterfactual_effects` | `test_eq_effect` | `z_c` in `client_screening_round.csv` |
| `eq:directional_v3` | Directional conflict projection $A_{i,t}^c$ | `twincred.twin.signals.compute_directional_conflict` | `test_eq_directional_conflict` | `dir_conflicts` in screening logs |
| `eq:class_harm_v3` | Dimensionless class harm $h_{i,t}^c$ | `twincred.twin.signals.compute_class_harm` | `test_eq_class_harm` | `h_c` in screening logs |
| `eq:harm_v3` | Sparse-plus-tail composite harm $H_{i,t}$ | `twincred.twin.signals.compute_class_harm` | `test_eq_harm` | `harm` in `client_screening_round.csv` |
| `eq:residual_v3` | Clipped residual $\bar{r}_{i,t}^c$ | `twincred.twin.state.ClientTwin.update_effects_ema` | `test_eq_residual` | `r_bar` in twin history |
| `eq:innovation_v3` | Sparse-plus-tail behavioral innovation $I_{i,t}$ | `twincred.twin.signals.compute_twin_innovation` | `test_eq_innovation` | `innovation` in `client_screening_round.csv` |
| `eq:geometry_v3` | Coordinate median cosine discrepancy $G_{i,t}$ | `twincred.twin.signals.compute_geometry_discrepancy` | `test_eq_geometry` | `G_i` in `client_screening_round.csv` |
| `eq:freshness_v3` | Twin freshness coefficient $\xi_{i,t}$ | `twincred.twin.predict.compute_freshness_coefficient` | `test_eq_freshness` | `xi` in twin state |
| `eq:prediction_v3` | Decay-weighted expected response $\widetilde{\mu}_{i,t}^c$ | `twincred.twin.predict.compute_predicted_effects` | `test_eq_prediction` | `predicted_mu` in twin state |
| `eq:robust_ema_mean_v3` | Robust effect mean EMA $\mu_{i,t+1}^c$ | `twincred.twin.state.ClientTwin.update_effects_ema` | `test_eq_ema_mean` | `mu` in checkpoint |
| `eq:robust_ema_var_v3` | Robust effect variance EMA $v_{i,t+1}^c$ | `twincred.twin.state.ClientTwin.update_effects_ema` | `test_eq_ema_var` | `v` in checkpoint |
| `eq:normalize_v3` | Empirical quantile normalization $\rho_X(x)$ | `twincred.twin.calibrate.SignalQuantiles.normalize` | `test_eq_normalization` | `rho_H`, `rho_I`, `rho_G` |
| `eq:risk_v3` | Multi-criteria composite risk index $R_{i,t}$ | `twincred.twin.credibility.compute_composite_risk` | `test_eq_risk` | `risk` in `client_screening_round.csv` |
| `eq:eligible_v3` | Pre-aggregation screening gate $\mathcal{V}_t$ | `twincred.twin.credibility.filter_eligible_clients` | `test_eq_eligible` | `eligible_clients` in `round_metrics.csv` |
| `eq:trust_update_v3` | Tentative credibility update $\kappa_{i,t}^+$ | `twincred.twin.credibility.update_credibility` | `test_eq_trust_update` | `credibility` in `client_screening_round.csv` |
| `eq:weights_v3` | Sample-count & credibility weights $w_{i,t}$ | `twincred.twin.credibility.compute_aggregation_weights` | `test_eq_weights` | `w_i` in `client_screening_round.csv` |
| `eq:aggregate_v3` | Aggregate candidate displacement $\mathbf{d}_t$ | `twincred.twin.credibility.compute_aggregate_displacement` | `test_eq_aggregate` | `aggregate_d_t` |
| `eq:guard_delta_v3` | Disjoint guard loss differences $D_c(\eta)$ | `twincred.twin.guard.evaluate_guard_step_uncertainty` | `test_eq_guard_step` | `guard_round.csv` |
| `eq:guard_class_v3` | Simultaneous upper confidence bound $\mathrm{UCB}_c(\eta)$ | `twincred.twin.guard.evaluate_guard_step_uncertainty` | `test_eq_guard_step` | `guard_round.csv` |
| `eq:global_update_v3` | Atomic parameter commit $\boldsymbol{\theta}_{t+1}$ | `twincred.twin.guard.apply_global_update` | `test_eq_global_update` | `checkpoints/checkpoint_final.pt` |

---

## 3. Authoritative Experimental Matrix (100 Rounds, 10 Seeds)

- **Datasets**: `CICIoT2023` (8 classes), `Edge-IIoTset` (15 classes)
- **Methods**: `TwinCred-FL`, `FedAvg`, `TrimmedMean`, `TrustFed-IDS-adapted`, `FL-TWIN-adapted`
- **Conditions**: `clean`, `sign_flip`, `gaussian_noise`, `label_flip` (50% ratio), `model_replacement` (white-box)
- **Seeds**: `[7, 11, 17, 23, 31, 37, 41, 43, 47, 53]`
- **Clients**: 10 clients, Dirichlet $\alpha = 0.3$, $20\%$ Byzantine adversaries ($M=2$).
- **Total Primary Matrix Runs**: $2 \times 5 \times 5 \times 10 = 500$ runs.
- **Rounds**: Exactly 100 attempted rounds per run.

## 4. Verification and Execution Commands

```bash
# Run single experiment
python scripts/run_single.py --dataset ciciot2023 --method TwinCred-FL --seed 7 --condition clean --rounds 100

# Run full matrix with deterministic resume
python scripts/run_matrix.py --runs-dir runs/v2_refined --rounds 100

# Run ablations
python scripts/run_ablations.py --dataset ciciot2023 --ablation all --rounds 100

# Verify single run artifacts
python scripts/verify_run.py runs/v2_refined/<run_id>

# Verify entire matrix completeness
python scripts/verify_matrix.py --runs-dir runs/v2_refined

# Aggregate results into publication tables
python scripts/aggregate_results.py --runs-dir runs/v2_refined --reports-dir reports
```

---

## 5. Citation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25449560.svg)](https://doi.org/10.5281/zenodo.25449560)

Citation metadata are provided in [`CITATION.cff`](CITATION.cff) (exposed through GitHub's **Cite this repository** panel) and [`.zenodo.json`](.zenodo.json) for Zenodo archiving.

- **Repository**: <https://github.com/iam-ata/TwinCred-FL>
- **Archived Release (`v1.0.0`) DOI**: [`10.5281/zenodo.25449560`](https://doi.org/10.5281/zenodo.25449560)
- **Concept DOI (all versions)**: [`10.5281/zenodo.25449559`](https://doi.org/10.5281/zenodo.25449559)
- **License**: See [`LICENSE`](LICENSE) (all rights reserved; viewable for research transparency, verification, and scholarly citation).

```bibtex
@software{derakhshanfard2026twincredfl,
  author       = {Derakhshanfard, Nahideh and Mohammadi, Ata},
  title        = {TwinCred-FL: Digital Twin-Guided, Credibility-Aware Federated Learning for Cloud-IoT Intrusion Detection},
  year         = {2026},
  version      = {1.0.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25449560},
  url          = {https://doi.org/10.5281/zenodo.25449560}
}
```
