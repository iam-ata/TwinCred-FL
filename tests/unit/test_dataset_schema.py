"""
Smoke tests verifying dataset audit manifest consistency and schema adherence.
"""

from pathlib import Path
import json
import pandas as pd
import pytest


def test_dataset_audit_csv_exists_and_valid():
    audit_path = Path("data/manifests/dataset_audit.csv")
    assert audit_path.exists(), "dataset_audit.csv missing from data/manifests/"

    df = pd.read_csv(audit_path)
    assert len(df) == 2, "Expected exactly 2 dataset records (CICIoT2023, Edge-IIoTset)"
    assert set(df["dataset"].tolist()) == {"CICIoT2023", "Edge-IIoTset"}

    # Verify column presence
    expected_cols = [
        "dataset", "kaggle_slug", "kaggle_version", "source_sha256", "split_rule",
        "feature_map_sha256", "label_map_sha256", "raw_rows", "usable_rows", "classes",
        "private_train_rows", "probe_rows", "guard_rows", "calibration_rows",
        "model_validation_rows", "sealed_test_rows", "cross_split_duplicate_rows",
        "missing_reference_classes", "group_leakage_warning"
    ]
    for col in expected_cols:
        assert col in df.columns, f"Missing column {col} in dataset_audit.csv"

    # Verify row counts and non-zero splits
    assert (df["raw_rows"] > 10_000_000).all()
    assert (df["private_train_rows"] > 0).all()
    assert (df["probe_rows"] > 0).all()
    assert (df["guard_rows"] > 0).all()
    assert (df["sealed_test_rows"] > 0).all()
    assert (df["missing_reference_classes"] == 0).all()


def test_manifest_class_coverage():
    ciciot_manifest = Path("data/manifests/ciciot2023_manifest.json")
    edge_manifest = Path("data/manifests/edge_iiotset_manifest.json")

    assert ciciot_manifest.exists()
    assert edge_manifest.exists()

    with open(ciciot_manifest) as f:
        cic = json.load(f)
    assert len(cic["classes"]) == 8
    assert all(count > 0 for count in cic["classes"].values())

    with open(edge_manifest) as f:
        edge = json.load(f)
    assert len(edge["classes"]) == 15
    assert all(count > 0 for count in edge["classes"].values())
