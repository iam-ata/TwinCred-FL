"""
Feature preprocessing without data leakage.
Scaler is fitted strictly on server-authorized CALIBRATION features,
never on private client training data or held-out test data.
"""

from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler
from twincred.utils.atomic_io import atomic_write_json
from twincred.utils.hashing import hash_dict


class FeaturePreprocessor:
    """Standardizes tabular features using calibration-fitted parameters."""

    def __init__(self):
        self.scaler = StandardScaler()
        self.is_fitted = False
        self.feature_names: List[str] = []
        self.transform_hash: str = ""

    def fit(self, calibration_features: np.ndarray, feature_names: List[str]) -> "FeaturePreprocessor":
        clean_cal = np.nan_to_num(calibration_features, nan=0.0, posinf=1e6, neginf=-1e6)
        self.scaler.fit(clean_cal)
        self.is_fitted = True
        self.feature_names = list(feature_names)

        meta = {
            "mean": self.scaler.mean_.tolist(),
            "scale": self.scaler.scale_.tolist(),
            "feature_names": self.feature_names,
        }
        self.transform_hash = hash_dict(meta)
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Preprocessor has not been fitted on calibration data.")
        transformed = self.scaler.transform(features)
        # Clip extreme outliers to [-10, 10] for numerical stability
        return np.clip(transformed, -10.0, 10.0).astype(np.float32)

    def save(self, file_path: Path) -> None:
        data = {
            "is_fitted": self.is_fitted,
            "feature_names": self.feature_names,
            "mean": self.scaler.mean_.tolist() if self.is_fitted else [],
            "scale": self.scaler.scale_.tolist() if self.is_fitted else [],
            "transform_hash": self.transform_hash,
        }
        atomic_write_json(file_path, data)

    @classmethod
    def load(cls, file_path: Path) -> "FeaturePreprocessor":
        import json
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        pre = cls()
        pre.is_fitted = data["is_fitted"]
        pre.feature_names = data["feature_names"]
        pre.scaler.mean_ = np.array(data["mean"], dtype=np.float64)
        pre.scaler.scale_ = np.array(data["scale"], dtype=np.float64)
        pre.transform_hash = data["transform_hash"]
        return pre
