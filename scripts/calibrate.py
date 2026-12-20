"""
Calibration script for TwinCred-FL (Section 5 of IMPLEMENTATION_INSTRUCTIONS.md).
Fits preprocessor scaler and signal quantiles (q50, q95, B, d_c, tau_R, tau_H, b_c)
strictly on clean-development calibration data.
Prevents false rejection of honest non-IID clients while establishing rigorous screening bounds.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List
import numpy as np
import torch

# Ensure src is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from twincred.datasets.ingest import load_and_validate_tabular_data
from twincred.datasets.label_map import CICIOT2023_LABEL_MAP, EDGE_IIOTSET_LABEL_MAP
from twincred.datasets.preprocess import FeaturePreprocessor
from twincred.datasets.schema import CICIOT2023_SCHEMA, EDGE_IIOTSET_SCHEMA
from twincred.fl.client import FLClient
from twincred.models.cnn1d import Compact1DCNN
from twincred.twin.calibrate import CalibrationProfile, SignalQuantiles
from twincred.twin.effect_probe import compute_classwise_ref_loss, compute_counterfactual_effects
from twincred.twin.signals import (
    clip_update_displacement,
    compute_class_harm,
    compute_geometry_discrepancy,
)
from twincred.twin.credibility import compute_composite_risk
from twincred.utils.logging import get_logger

logger = get_logger("calibrate")


def calibrate_from_splits(
    dataset_name: str,
    splits_dir: Path,
    raw_path: Path,
    output_profile_path: Path,
    seed: int = 7,
    device_str: str = "auto",
    max_raw_rows: int = None,
) -> CalibrationProfile:
    logger.info(f"=== Starting Clean Development Calibration for {dataset_name} ===")
    logger.info(f"Splits dir: {splits_dir} | Seed: {seed}")

    torch.manual_seed(seed)
    np.random.seed(seed)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)
    logger.info(f"Calibration Device: {device}")

    # 1. Load metadata and preprocessor
    with open(splits_dir / "split_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    num_features = meta["total_features"]
    num_classes = meta["num_classes"]
    num_clients = meta["num_clients"]

    scaler_path = splits_dir / "fitted_scaler.json"
    preprocessor = FeaturePreprocessor.load(scaler_path)

    # 2. Load pre-partitioned indices and data
    npz = np.load(splits_dir / "partitions.npz")
    if "features" in npz and "labels" in npz:
        features = npz["features"]
        labels = npz["labels"]
    else:
        schema = CICIOT2023_SCHEMA if dataset_name == "ciciot2023" else EDGE_IIOTSET_SCHEMA
        label_map = CICIOT2023_LABEL_MAP if dataset_name == "ciciot2023" else EDGE_IIOTSET_LABEL_MAP
        features, labels, _ = load_and_validate_tabular_data(
            file_path=raw_path,
            schema=schema,
            label_map=label_map,
            max_total_rows=max_raw_rows,
            seed=seed,
        )

    probe_idx = npz["probe_idx"]
    guard_idx = npz["guard_idx"]
    cal_idx = npz["cal_idx"]

    # Transform probe and guard
    X_probe = preprocessor.transform(features[probe_idx])
    y_probe = labels[probe_idx]
    X_guard = preprocessor.transform(features[guard_idx])
    y_guard = labels[guard_idx]

    ref_probe = {}
    ref_guard = {}
    for c in range(num_classes):
        ref_probe[c] = torch.tensor(X_probe[y_probe == c], dtype=torch.float32)
        ref_guard[c] = torch.tensor(X_guard[y_guard == c], dtype=torch.float32)

    # 4. Initialize model on calibration set
    model = Compact1DCNN(num_features=num_features, num_classes=num_classes).to(device)

    # 5. Measure clean-development replay updates from clients
    clients = {}
    client_updates = []
    update_norms = []

    for cid in range(num_clients):
        c_idx = npz[f"client_{cid}_idx"]
        # Use first min(len, 2000) samples for calibration replay
        sample_size = min(len(c_idx), 2000)
        chosen_idx = c_idx[:sample_size]
        X_c = torch.tensor(preprocessor.transform(features[chosen_idx]), dtype=torch.float32)
        y_c = torch.tensor(labels[chosen_idx], dtype=torch.int64)

        fl_client = FLClient(client_id=cid, learning_rate=1e-3, batch_size=128, local_epochs=1)
        u = fl_client.train(model, X_c, y_c, round_idx=0, device=device)
        client_updates.append(u)
        update_norms.append(float(torch.norm(u.update_tensor, p=2).item()))

    # Calibrate clipping bound B from 95th percentile of clean updates (Section 5)
    B_calib = float(np.percentile(update_norms, 95)) * 1.5
    B_calib = max(B_calib, 1.0)
    logger.info(f"Calibrated Displacement Clipping Bound B: {B_calib:.4f}")

    # 6. Clip updates and compute geometry and effects
    clipped_tensors = {}
    for u in client_updates:
        clipped, _, _ = clip_update_displacement(u.update_tensor, B_calib)
        clipped_tensors[u.client_id] = clipped

    stacked = torch.stack(list(clipped_tensors.values()), dim=0)
    median_vec = torch.median(stacked, dim=0).values

    geometries = []
    for cid, u_bar in clipped_tensors.items():
        g = compute_geometry_discrepancy(u_bar, median_vec)
        geometries.append(g)

    # Compute counterfactual effects
    scale_s = np.ones(num_classes, dtype=np.float64)
    all_z_c = []
    for cid, u_bar in clipped_tensors.items():
        z_c = compute_counterfactual_effects(
            global_model=model,
            clipped_update=u_bar,
            reference_probe=ref_probe,
            scale_s=scale_s,
            device=device,
        )
        all_z_c.append(z_c)

    all_z_arr = np.array(all_z_c) # [K, C_d]

    # Calibrate class-specific harm allowance d_c from 95th percentile of negative fluctuations (Section 5)
    # in honest non-IID conditions:
    harm_allowance_d = np.zeros(num_classes, dtype=np.float64)
    for c in range(num_classes):
        neg_z = -all_z_arr[:, c]
        p95_neg = float(np.percentile(neg_z, 95))
        harm_allowance_d[c] = max(0.0, p95_neg * 1.2 + 0.05)

    logger.info(f"Calibrated class-specific harm allowances d_c: {np.round(harm_allowance_d, 4)}")

    # Compute clean harms
    harms = []
    for z_c in all_z_c:
        h = compute_class_harm(z_c, harm_allowance_d)
        harms.append(h)

    # 7. Fit Quantiles
    q50_H = float(np.percentile(harms, 50))
    q95_H = float(np.percentile(harms, 95))
    if q95_H <= q50_H:
        q95_H = q50_H + 0.1

    q50_G = float(np.percentile(geometries, 50))
    q95_G = float(np.percentile(geometries, 95))
    if q95_G <= q50_G:
        q95_G = q50_G + 0.1

    quantiles_H = SignalQuantiles(q50=q50_H, q95=q95_H)
    quantiles_I = SignalQuantiles(q50=0.0, q95=1.0)
    quantiles_G = SignalQuantiles(q50=q50_G, q95=q95_G)

    # Compute composite risks for clean cohort
    risks = []
    for h, g in zip(harms, geometries):
        rho_H = quantiles_H.normalize(h)
        rho_G = quantiles_G.normalize(g)
        r = compute_composite_risk(rho_H=rho_H, rho_I=None, rho_G=rho_G)
        risks.append(r)

    # Calibrate thresholds: benign risk Q95, catastrophic harm Q99 (Section 5)
    tau_R = float(np.percentile(risks, 95)) + 0.10
    tau_R = min(max(tau_R, 0.70), 0.98)

    tau_H = float(np.percentile(harms, 99)) + 0.20
    tau_H = max(tau_H, 0.50)

    # Guard allowance from initial guard loss
    init_guard_losses = compute_classwise_ref_loss(model, ref_guard, device)
    b_c = np.clip(init_guard_losses * 0.15, 0.05, 0.50)
    b_avg = float(np.mean(b_c))

    profile = CalibrationProfile(
        dataset_name=dataset_name,
        clipping_bound_B=B_calib,
        scale_s=scale_s,
        harm_allowance_d=harm_allowance_d,
        quantiles_H=quantiles_H,
        quantiles_I=quantiles_I,
        quantiles_G=quantiles_G,
        tau_R=tau_R,
        tau_H=tau_H,
        b_c=b_c,
        b_avg=b_avg,
    )

    output_profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile.save(output_profile_path)
    logger.info(f"Calibration Profile saved to {output_profile_path}")
    logger.info(f"Calibrated: tau_R={tau_R:.4f}, tau_H={tau_H:.4f}, b_avg={b_avg:.4f}")
    return profile


def main():
    parser = argparse.ArgumentParser(description="Calibrate preprocessor and signal quantiles on clean-dev data.")
    parser.add_argument("--dataset", choices=["ciciot2023", "edge_iiotset"], required=True)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--splits-dir", type=Path, default=None)
    parser.add_argument("--raw-path", type=Path, default=None)
    parser.add_argument("--output-profile", type=Path, default=None)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--max-raw-rows", type=int, default=None)
    args = parser.parse_args()

    if args.splits_dir is None:
        args.splits_dir = Path(f"data/splits/{args.dataset}_seed{args.seed}")

    if args.raw_path is None:
        if args.dataset == "ciciot2023":
            args.raw_path = Path("data/raw/ciciot2023/ciciot23_link/train/train.csv")
            if args.max_raw_rows is None:
                args.max_raw_rows = 500000
        else:
            args.raw_path = Path("data/raw/edge_iiotset/edge_iiot_link/ML-EdgeIIoT-dataset.csv")

    if args.output_profile is None:
        args.output_profile = args.splits_dir / "calibration_profile.json"

    calibrate_from_splits(
        dataset_name=args.dataset,
        splits_dir=args.splits_dir,
        raw_path=args.raw_path,
        output_profile_path=args.output_profile,
        seed=args.seed,
        device_str=args.device,
        max_raw_rows=args.max_raw_rows,
    )


if __name__ == "__main__":
    main()
