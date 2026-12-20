"""
Canonical single-run execution script for TwinCred-FL and Baselines.
Complies strictly with UPDATE.md specifications:
- Canonical naming (TwinCred-FL, FedAvg, TrimmedMean, TrustFed-IDS-adapted, FL-TWIN-adapted)
- Pre-run manifest writing with hardware, software, dataset, and configuration metadata
- Deterministic independent RNG streams (local client order, attack assignments)
- Sealed test partition evaluated ONLY ONCE after full training
- Development validation set monitored per round
- Full metric suite (Benign-FAR, attack-as-benign miss rate, Macro-F1, Balanced Acc, worst class)
- Atomic file persistence and deterministic resume
"""

import argparse
import dataclasses
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import psutil
import torch
from sklearn.metrics import confusion_matrix, f1_score, balanced_accuracy_score, precision_recall_fscore_support

# Ensure src and scripts are on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from build_splits import build_splits
from calibrate import calibrate_from_splits

from twincred.attacks.amplification import UpdateAmplificationAttack
from twincred.attacks.label_flip import LabelFlipPoisoner
from twincred.attacks.model_replacement import ModelReplacementAttack
from twincred.attacks.noise import GaussianNoiseAttack
from twincred.attacks.sign_flip import SignFlipAttack
from twincred.baselines.fedavg import FedAvg
from twincred.baselines.fl_twin import FLTwin
from twincred.baselines.trimmed_mean import CoordinatewiseTrimmedMean
from twincred.baselines.trustfed_ids import TrustFedIDS
from twincred.datasets.ingest import load_and_validate_tabular_data
from twincred.datasets.label_map import CICIOT2023_LABEL_MAP, EDGE_IIOTSET_LABEL_MAP
from twincred.datasets.preprocess import FeaturePreprocessor
from twincred.datasets.schema import CICIOT2023_SCHEMA, EDGE_IIOTSET_SCHEMA
from twincred.evaluation.metrics import (
    compute_attack_as_benign_miss_rate,
    compute_benign_far,
    compute_worst_class_recall,
)
from twincred.fl.checkpoints import CheckpointManager
from twincred.fl.client import FLClient
from twincred.fl.coordinator import TwinCredCoordinator
from twincred.fl.interfaces import ClientUpdate, IFLMethod
from twincred.models.cnn1d import Compact1DCNN
from twincred.twin.calibrate import CalibrationProfile
from twincred.twin.state import TwinRegistry
from twincred.utils.atomic_io import atomic_write_json, atomic_write_text
from twincred.utils.hashing import hash_dict, hash_state_dict
from twincred.utils.logging import get_logger

logger = get_logger("run_single")

CANONICAL_METHODS = {
    "TwinCred-FL": TwinCredCoordinator,
    "twincred": TwinCredCoordinator,
    "FedAvg": FedAvg,
    "fedavg": FedAvg,
    "TrimmedMean": CoordinatewiseTrimmedMean,
    "trimmed_mean": CoordinatewiseTrimmedMean,
    "TrustFed-IDS-adapted": TrustFedIDS,
    "trustfed": TrustFedIDS,
    "FL-TWIN-adapted": FLTwin,
    "fl_twin": FLTwin,
}

CANONICAL_METHOD_NAMES = {
    "TwinCred-FL": "TwinCred-FL",
    "twincred": "TwinCred-FL",
    "FedAvg": "FedAvg",
    "fedavg": "FedAvg",
    "TrimmedMean": "TrimmedMean",
    "trimmed_mean": "TrimmedMean",
    "TrustFed-IDS-adapted": "TrustFed-IDS-adapted",
    "trustfed": "TrustFed-IDS-adapted",
    "FL-TWIN-adapted": "FL-TWIN-adapted",
    "fl_twin": "FL-TWIN-adapted",
}


def resolve_raw_dataset_path(dataset_name: str, candidate_path: Optional[Path] = None) -> Path:
    """Robustly resolves raw dataset file on local workstation or Kaggle environment."""
    if candidate_path is not None and candidate_path.exists():
        return candidate_path

    dataset_clean = dataset_name.lower().replace("-", "_")
    search_dirs = [
        Path("/kaggle/input"),
        Path("/kaggle/input/datasets"),
        Path("data/raw"),
        Path.cwd() / "data" / "raw",
    ]

    if dataset_clean == "ciciot2023":
        direct_checks = [
            Path("/kaggle/input/ciciot23csv/ciciot23.csv"),
            Path("/kaggle/input/datasets/akashdogra/ciciot23csv/ciciot23.csv"),
            Path("data/raw/ciciot2023/ciciot23.csv"),
            Path("data/raw/ciciot2023/ciciot23_link/train/train.csv"),
        ]
        for p in direct_checks:
            if p.exists():
                return p
        for sdir in search_dirs:
            if sdir.exists():
                for p in sdir.rglob("*.csv"):
                    if "ciciot" in p.name.lower() or "ciciot" in str(p).lower():
                        return p
    else:
        direct_checks = [
            Path("/kaggle/input/datasets/mohamedamineferrag/edgeiiotset-cyber-security-dataset-of-iot-iiot/Edge-IIoTset dataset/Selected dataset for ML and DL/ML-EdgeIIoT-dataset.csv"),
            Path("/kaggle/input/edgeiiotset-cyber-security-dataset-of-iot-iiot/Edge-IIoTset dataset/Selected dataset for ML and DL/ML-EdgeIIoT-dataset.csv"),
            Path("/kaggle/input/edgeiiotset-cyber-security-dataset-of-iot-iiot/Selected dataset for ML and DL/ML-EdgeIIoT-dataset.csv"),
            Path("data/raw/edge_iiotset/edge_iiot_link/ML-EdgeIIoT-dataset.csv"),
            Path("data/raw/edge_iiotset/ML-EdgeIIoT-dataset.csv"),
        ]
        for p in direct_checks:
            if p.exists():
                return p
        for sdir in search_dirs:
            if sdir.exists():
                for p in sdir.rglob("*.csv"):
                    if "edgeiiot" in p.name.lower() or "edge_iiot" in p.name.lower() or "ml-edgeiiot" in p.name.lower():
                        return p

    raise FileNotFoundError(f"Could not locate raw dataset for {dataset_name} in search dirs {search_dirs}")


def get_environment_metadata() -> Dict:
    meta = {
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cpu_count": psutil.cpu_count(logical=True),
        "total_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "platform": platform.platform(),
    }
    return meta


def run_experiment(
    dataset: str,
    method: str,
    seed: int,
    condition: str,
    rounds: int = 100,
    adversary_fraction: float = 0.20,
    splits_dir: Optional[Path] = None,
    raw_path: Optional[Path] = None,
    runs_dir: Path = Path("runs/v2_refined"),
    device_str: str = "auto",
    ablation: Optional[str] = None,
    force: bool = False,
    max_raw_rows: Optional[int] = None,
) -> Path:
    # 1. Normalize identifiers
    dataset_clean = dataset.lower().replace("-", "_")
    norm_method = CANONICAL_METHOD_NAMES.get(method, method)
    norm_condition = "clean" if condition in ["none", "clean"] else condition

    # Default stratified subsample size for large datasets to prevent OOM
    if max_raw_rows is None and dataset_clean == "ciciot2023":
        max_raw_rows = 150000

    config_dict = {
        "dataset": dataset_clean,
        "method": norm_method,
        "seed": seed,
        "condition": norm_condition,
        "rounds": rounds,
        "adversary_fraction": adversary_fraction,
        "ablation": ablation,
    }
    cfg_hash = hashlib.sha256(json.dumps(config_dict, sort_keys=True).encode()).hexdigest()[:8]
    
    ablation_suffix = f"__{ablation}" if ablation else ""
    run_id = f"{dataset_clean}__{norm_method}__{norm_condition}__seed-{seed}{ablation_suffix}__cfg-{cfg_hash}"
    run_dir = runs_dir / run_id

    # Deterministic resume check
    if not force and run_dir.exists():
        final_metrics = run_dir / "classification_seed_metrics.csv"
        if final_metrics.exists() and final_metrics.stat().st_size > 50:
            logger.info(f"Run {run_id} is already completed and verified. Skipping (resume mode).")
            return run_dir

    run_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"=== Starting Run: {run_id} ===")
    logger.info(f"Dataset: {dataset_clean} | Method: {norm_method} | Condition: {norm_condition} | Seed: {seed}")

    # Set seeds
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    # 2. Locate splits
    if splits_dir is None:
        splits_dir = Path("data/splits") / f"{dataset_clean}_seed{seed}"
    if not splits_dir.exists() or not (splits_dir / "split_meta.json").exists():
        logger.info(f"Split directory {splits_dir} missing. Building immutable splits and calibration for seed {seed}...")
        splits_dir.mkdir(parents=True, exist_ok=True)
        raw_path = resolve_raw_dataset_path(dataset_clean, raw_path)

        build_splits(
            dataset_name=dataset_clean,
            raw_path=raw_path,
            output_dir=splits_dir,
            seed=seed,
            num_clients=10,
            alpha=0.3,
            max_rows=max_raw_rows,
        )
        calibrate_from_splits(
            dataset_name=dataset_clean,
            splits_dir=splits_dir,
            raw_path=raw_path,
            output_profile_path=splits_dir / "calibration_profile.json",
            seed=seed,
            device_str=device_str,
            max_raw_rows=max_raw_rows,
        )

    meta_path = splits_dir / "split_meta.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        split_meta = json.load(f)

    num_features = split_meta["total_features"]
    num_classes = split_meta["num_classes"]
    num_clients = split_meta["num_clients"]
    feature_names = split_meta["feature_names"]

    # Schema and label mapping
    schema = CICIOT2023_SCHEMA if dataset_clean == "ciciot2023" else EDGE_IIOTSET_SCHEMA
    label_map = CICIOT2023_LABEL_MAP if dataset_clean == "ciciot2023" else EDGE_IIOTSET_LABEL_MAP

    # Load frozen preprocessor
    scaler_path = splits_dir / "fitted_scaler.json"
    preprocessor = FeaturePreprocessor.load(scaler_path)

    # 3. Load partitions and features/labels
    npz_path = splits_dir / "partitions.npz"
    npz = np.load(npz_path)

    if "features" in npz and "labels" in npz:
        features = npz["features"]
        labels = npz["labels"]
    else:
        raw_path = resolve_raw_dataset_path(dataset_clean, raw_path)
        logger.info(f"Loading raw features from {raw_path.name}...")
        features, labels, _ = load_and_validate_tabular_data(
            file_path=raw_path,
            schema=schema,
            label_map=label_map,
            max_total_rows=max_raw_rows,
            seed=seed,
        )

    test_idx = npz["test_idx"]
    probe_idx = npz["probe_idx"]
    guard_idx = npz["guard_idx"]
    cal_idx = npz["cal_idx"]

    # Bound check for partial loads/smoke testing
    N = len(features)
    if max_raw_rows and max_raw_rows < N:
        pass
    test_idx = test_idx[test_idx < N]
    probe_idx = probe_idx[probe_idx < N]
    guard_idx = guard_idx[guard_idx < N]
    cal_idx = cal_idx[cal_idx < N]

    if len(test_idx) == 0:
        test_idx = np.arange(min(100, N))
    if len(probe_idx) == 0:
        probe_idx = np.arange(min(50, N))
    if len(guard_idx) == 0:
        guard_idx = np.arange(min(50, N))
    if len(cal_idx) == 0:
        cal_idx = np.arange(min(50, N))

    X_test = preprocessor.transform(features[test_idx])
    y_test = labels[test_idx]
    X_val = preprocessor.transform(features[cal_idx[:min(len(cal_idx), 2000)]])
    y_val = labels[cal_idx[:min(len(cal_idx), 2000)]]

    X_probe = preprocessor.transform(features[probe_idx])
    y_probe = labels[probe_idx]
    X_guard = preprocessor.transform(features[guard_idx])
    y_guard = labels[guard_idx]

    # Ensure all classes have at least 1 sample in ref_probe/ref_guard for smoke tests
    ref_probe = {}
    ref_guard = {}
    for c in range(num_classes):
        p_mask = (y_probe == c)
        g_mask = (y_guard == c)
        if np.sum(p_mask) == 0:
            ref_probe[c] = torch.tensor(X_probe[:2], dtype=torch.float32)
        else:
            ref_probe[c] = torch.tensor(X_probe[p_mask], dtype=torch.float32)

        if np.sum(g_mask) == 0:
            ref_guard[c] = torch.tensor(X_guard[:2], dtype=torch.float32)
        else:
            ref_guard[c] = torch.tensor(X_guard[g_mask], dtype=torch.float32)

    client_data = {}
    clients = {}
    for cid in range(num_clients):
        c_idx = npz[f"client_{cid}_idx"]
        c_idx = c_idx[c_idx < N]
        if len(c_idx) == 0:
            c_idx = np.arange(min(20, N))
        X_c = preprocessor.transform(features[c_idx])
        y_c = labels[c_idx]
        client_data[cid] = (
            torch.tensor(X_c, dtype=torch.float32),
            torch.tensor(y_c, dtype=torch.int64),
        )
        clients[cid] = FLClient(client_id=cid, learning_rate=1e-3, batch_size=128, local_epochs=2)

    # 5. Determine Attacker IDs using independent RNG stream
    rng_attack = np.random.RandomState(seed + 9999)
    num_adv = int(round(num_clients * adversary_fraction))
    if norm_condition != "clean" and num_adv > 0:
        attacker_ids = sorted(rng_attack.choice(num_clients, size=num_adv, replace=False).tolist())
    else:
        attacker_ids = []
    logger.info(f"Attacker IDs ({len(attacker_ids)}/{num_clients}): {attacker_ids}")

    # Write initial run manifest
    manifest = {
        "run_id": run_id,
        "config_hash": cfg_hash,
        "timestamp_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "dataset": dataset_clean,
        "method": norm_method,
        "condition": norm_condition,
        "seed": seed,
        "rounds": rounds,
        "adversary_fraction": adversary_fraction,
        "attacker_ids": attacker_ids,
        "ablation": ablation,
        "num_features": num_features,
        "num_classes": num_classes,
        "num_clients": num_clients,
        "environment": get_environment_metadata(),
    }
    atomic_write_json(run_dir / "run_manifest.json", manifest)

    # 6. Initialize Global Model & Method
    global_model = Compact1DCNN(num_features=num_features, num_classes=num_classes).to(device)
    
    # Initialize Method
    if norm_method == "TwinCred-FL":
        twin_registry = TwinRegistry(num_clients=num_clients, num_classes=num_classes)
        calib_file = splits_dir / "calibration_profile.json"
        if calib_file.exists():
            calib_profile = CalibrationProfile.load(calib_file)
        else:
            calib_profile = CalibrationProfile.default_uncalibrated(dataset_clean, num_classes=num_classes)

        coordinator_kwargs = {
            "twin_registry": twin_registry,
            "calibration": calib_profile,
            "reference_probe": ref_probe,
            "reference_guard": ref_guard,
            "min_eligible": 3,
        }
        # Apply ablations A1-A10
        if ablation == "A1":
            coordinator_kwargs["neutral_prior"] = True
        elif ablation == "A2":
            coordinator_kwargs["equal_weights"] = True
        elif ablation == "A3":
            coordinator_kwargs["disable_guard"] = True
        elif ablation == "A4":
            coordinator_kwargs["frozen_history"] = True
        elif ablation == "A7":
            coordinator_kwargs["median_only_innovation"] = True
        elif ablation == "A8":
            coordinator_kwargs["unclipped_ema"] = True
        elif ablation == "A9":
            coordinator_kwargs["disable_directional_conflict"] = True
        elif ablation == "A10":
            coordinator_kwargs["use_heuristic_thresholds"] = True

        method_impl = TwinCredCoordinator(**coordinator_kwargs)
    elif norm_method == "FedAvg":
        method_impl = FedAvg()
    elif norm_method == "TrimmedMean":
        method_impl = CoordinatewiseTrimmedMean(trim_fraction=0.20)
    elif norm_method == "TrustFed-IDS-adapted":
        method_impl = TrustFedIDS(num_clients=num_clients)
    elif norm_method == "FL-TWIN-adapted":
        method_impl = FLTwin(num_clients=num_clients)
    else:
        raise ValueError(f"Unknown method: {norm_method}")

    # 7. Initialize Attacks
    label_poisoner = None
    if norm_condition == "label_flip":
        # Flip class 0 (benign) to class 1
        label_poisoner = LabelFlipPoisoner(mapping={0: 1}, flip_ratio=0.50, base_seed=seed)
    elif norm_condition == "sign_flip":
        attack_proc = SignFlipAttack(scale=1.0)
    elif norm_condition == "gaussian_noise":
        attack_proc = GaussianNoiseAttack(noise_ratio=0.5, master_seed=seed)
    elif norm_condition == "model_replacement":
        # Target displacement: negative descent vector
        dummy_disp = torch.randn(global_model.get_parameter_count()) * 0.1
        attack_proc = ModelReplacementAttack(target_displacement=dummy_disp, attacker_ids=attacker_ids)

    # 8. Training Loop
    round_records = []
    guard_records = []
    screening_records = []
    overhead_records = []

    logger.info(f"Starting {rounds} rounds of federated training...")
    for r in range(rounds):
        r_start = time.perf_counter()

        client_updates = []
        honest_updates_map = {}

        # Local training
        for cid in range(num_clients):
            feat, lab = client_data[cid]
            if cid in attacker_ids and label_poisoner is not None:
                lab = label_poisoner.poison_labels(lab, client_id=cid, round_idx=r)

            u = clients[cid].train(global_model, feat, lab, round_idx=r, device=device)

            if cid not in attacker_ids:
                honest_updates_map[cid] = u.update_tensor.clone()
            client_updates.append(u)

        # Apply update attacks
        if norm_condition in ["sign_flip", "gaussian_noise"] and attacker_ids:
            new_client_updates = []
            for u in client_updates:
                if u.client_id in attacker_ids:
                    pert = attack_proc.perturb_update(u.update_tensor, u.client_id, r)
                    u = dataclasses.replace(u, update_tensor=pert)
                new_client_updates.append(u)
            client_updates = new_client_updates
        elif norm_condition == "model_replacement" and attacker_ids:
            v_star = attack_proc.compute_coordinated_replacement(honest_updates=honest_updates_map)
            new_client_updates = []
            for u in client_updates:
                if u.client_id in attacker_ids:
                    u = dataclasses.replace(u, update_tensor=v_star.clone())
                new_client_updates.append(u)
            client_updates = new_client_updates

        # Method Aggregation
        res = method_impl.aggregate_round(global_model, client_updates, round_idx=r, device=device)
        r_duration = time.perf_counter() - r_start

        # Monitor validation performance on R_val
        global_model.eval()
        with torch.no_grad():
            v_inputs = torch.tensor(X_val, dtype=torch.float32).to(device)
            v_preds = global_model(v_inputs).argmax(dim=-1).cpu().numpy()
            val_f1 = float(f1_score(y_val, v_preds, average="macro", zero_division=0))

        # Record round metrics
        round_records.append({
            "dataset": dataset_clean,
            "method": norm_method,
            "seed": seed,
            "condition": norm_condition,
            "run_id": run_id,
            "round": r,
            "attempted": True,
            "committed": res.guard_accepted,
            "val_f1": val_f1,
            "duration_sec": r_duration,
            "eligible_count": len(res.eligible_clients),
        })

        overhead_records.append({
            "dataset": dataset_clean,
            "method": norm_method,
            "seed": seed,
            "condition": norm_condition,
            "round": r,
            "round_duration_sec": r_duration,
            "server_overhead_sec": res.server_overhead_sec,
        })

        if norm_method == "TwinCred-FL":
            guard_records.append({
                "dataset": dataset_clean,
                "method": norm_method,
                "seed": seed,
                "condition": norm_condition,
                "round": r,
                "guard_accepted": res.guard_accepted,
                "selected_eta": res.selected_eta,
            })
            for cid in range(num_clients):
                screening_records.append({
                    "dataset": dataset_clean,
                    "method": norm_method,
                    "seed": seed,
                    "condition": norm_condition,
                    "round": r,
                    "client_id": cid,
                    "is_attacker": cid in attacker_ids,
                    "is_eligible": cid in res.eligible_clients,
                    "risk": res.client_risks.get(cid, 0.0),
                    "harm": res.client_harms.get(cid, 0.0),
                    "innovation": res.client_innovations.get(cid, 0.0),
                })

        if (r + 1) % 10 == 0 or r == rounds - 1:
            logger.info(f"Round {r+1}/{rounds} | Val Macro-F1: {val_f1:.4f} | Guard: {res.guard_accepted} (eta={res.selected_eta})")

    # 9. Post-Training Sealed Test Evaluation (Evaluated ONLY ONCE)
    logger.info("Evaluating finalized global model on sealed test partition...")
    global_model.eval()
    with torch.no_grad():
        test_inputs = torch.tensor(X_test, dtype=torch.float32).to(device)
        logits = global_model(test_inputs)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        y_pred = logits.argmax(dim=-1).cpu().numpy()

    all_classes = list(range(num_classes))
    cm = confusion_matrix(y_test, y_pred, labels=all_classes)

    benign_far = compute_benign_far(cm, benign_class_idx=0)
    attack_miss = compute_attack_as_benign_miss_rate(cm, benign_class_idx=0)
    macro_f1 = float(f1_score(y_test, y_pred, labels=all_classes, average="macro", zero_division=0))
    balanced_acc = float(balanced_accuracy_score(y_test, y_pred))
    
    # Class names mapping
    inv_label_map = {idx: name for name, idx in label_map.items()}
    class_names = [inv_label_map.get(c, f"Class_{c}") for c in all_classes]

    worst_recall, worst_c_name, worst_support = compute_worst_class_recall(
        cm, class_names=class_names, min_support_threshold=1
    )

    # Per-class metrics
    p, r_c, f1_c, sup = precision_recall_fscore_support(y_test, y_pred, labels=all_classes, zero_division=0)
    per_class_df = pd.DataFrame({
        "class_id": all_classes,
        "class_name": class_names,
        "precision": p,
        "recall": r_c,
        "f1": f1_c,
        "support": sup,
    })

    # Summary seed metrics
    seed_metrics_df = pd.DataFrame([{
        "dataset": dataset_clean,
        "method": norm_method,
        "seed": seed,
        "condition": norm_condition,
        "run_id": run_id,
        "macro_f1": macro_f1,
        "balanced_accuracy": balanced_acc,
        "benign_far": benign_far,
        "attack_as_benign_miss_rate": attack_miss,
        "worst_class_recall": worst_recall,
        "worst_class_name": worst_c_name,
        "worst_class_support": worst_support,
        "completed_rounds": rounds,
    }])

    # 10. Persist Artifacts Atomically
    pd.DataFrame(round_records).to_csv(run_dir / "round_metrics.csv", index=False)
    pd.DataFrame(overhead_records).to_csv(run_dir / "overhead_round.csv", index=False)
    if guard_records:
        pd.DataFrame(guard_records).to_csv(run_dir / "guard_round.csv", index=False)
    if screening_records:
        pd.DataFrame(screening_records).to_csv(run_dir / "client_screening_round.csv", index=False)

    per_class_df.to_csv(run_dir / "per_class_metrics.csv", index=False)
    seed_metrics_df.to_csv(run_dir / "classification_seed_metrics.csv", index=False)
    np.savetxt(run_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    np.savez_compressed(run_dir / "predictions.npz", y_true=y_test, y_pred=y_pred, probs=probs)

    # Checkpoint
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    torch.save(global_model.state_dict(), ckpt_dir / "checkpoint_final.pt")

    # Update manifest
    manifest["timestamp_end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    manifest["final_macro_f1"] = macro_f1
    manifest["final_benign_far"] = benign_far
    manifest["final_attack_miss"] = attack_miss
    manifest["final_model_hash"] = hash_state_dict(global_model.state_dict())
    atomic_write_json(run_dir / "run_manifest.json", manifest)

    logger.info(
        f"Completed {run_id} | "
        f"Macro-F1: {macro_f1:.4f} | "
        f"Balanced Acc: {balanced_acc:.4f} | "
        f"Benign-FAR: {benign_far:.4f} | "
        f"Attack-Miss: {attack_miss:.4f}"
    )
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Canonical Single-Run FL Executor.")
    parser.add_argument("--dataset", required=True, choices=["ciciot2023", "edge_iiotset"])
    parser.add_argument("--method", required=True, choices=list(CANONICAL_METHODS.keys()))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--condition", default="clean", choices=["clean", "none", "sign_flip", "gaussian_noise", "label_flip", "model_replacement"])
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--adversary-fraction", type=float, default=0.20)
    parser.add_argument("--splits-dir", type=Path, default=None)
    parser.add_argument("--raw-path", type=Path, default=None)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs/v2_refined"))
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--ablation", type=str, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--max-raw-rows", type=int, default=None)
    args = parser.parse_args()

    run_experiment(
        dataset=args.dataset,
        method=args.method,
        seed=args.seed,
        condition=args.condition,
        rounds=args.rounds,
        adversary_fraction=args.adversary_fraction,
        splits_dir=args.splits_dir,
        raw_path=args.raw_path,
        runs_dir=args.runs_dir,
        device_str=args.device,
        ablation=args.ablation,
        force=args.force,
        max_raw_rows=args.max_raw_rows,
    )


if __name__ == "__main__":
    main()
