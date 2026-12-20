"""
Quantile calibration and robust signal normalization (Equation eq:normalization).
Calibration is performed strictly on clean-development replays.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np


@dataclass(frozen=True)
class SignalQuantiles:
    q50: float
    q95: float

    def normalize(self, x: float, epsilon: float = 1e-7) -> float:
        """
        Implements robust signal normalization (Equation eq:normalization):
            rho_X(x) = clip( (x - q_{0.50, X}) / (q_{0.95, X} - q_{0.50, X} + epsilon), 0, 1 )
        Handles quantile collapse gracefully.
        """
        denom = self.q95 - self.q50
        if abs(denom) < epsilon:
            # Collapsed quantiles: step function around median
            return 0.0 if x <= self.q50 else 1.0
        val = (x - self.q50) / (denom + epsilon)
        return float(np.clip(val, 0.0, 1.0))


@dataclass
class CalibrationProfile:
    dataset_name: str
    clipping_bound_B: float
    scale_s: np.ndarray       # shape [C_d]
    harm_allowance_d: np.ndarray # shape [C_d]
    quantiles_H: SignalQuantiles
    quantiles_I: SignalQuantiles
    quantiles_G: SignalQuantiles
    tau_R: float = 0.50       # composite risk threshold
    tau_H: float = 0.20       # hard harm threshold
    b_c: Optional[np.ndarray] = None # guard classwise allowance [C_d]
    b_avg: float = 0.05       # guard average allowance

    @classmethod
    def default_uncalibrated(cls, dataset_name: str, num_classes: int) -> "CalibrationProfile":
        """Provides safe non-zero defaults for initial smoke tests before calibration script runs."""
        return cls(
            dataset_name=dataset_name,
            clipping_bound_B=5.0,
            scale_s=np.ones(num_classes, dtype=np.float64),
            harm_allowance_d=np.zeros(num_classes, dtype=np.float64),
            quantiles_H=SignalQuantiles(q50=0.0, q95=0.5),
            quantiles_I=SignalQuantiles(q50=0.0, q95=1.0),
            quantiles_G=SignalQuantiles(q50=0.1, q95=0.8),
            tau_R=0.50,
            tau_H=0.20,
            b_c=np.full(num_classes, 0.1, dtype=np.float64),
            b_avg=0.05,
        )

    def to_dict(self) -> Dict:
        return {
            "dataset_name": self.dataset_name,
            "clipping_bound_B": float(self.clipping_bound_B),
            "scale_s": self.scale_s.tolist(),
            "harm_allowance_d": self.harm_allowance_d.tolist(),
            "quantiles_H": {"q50": float(self.quantiles_H.q50), "q95": float(self.quantiles_H.q95)},
            "quantiles_I": {"q50": float(self.quantiles_I.q50), "q95": float(self.quantiles_I.q95)},
            "quantiles_G": {"q50": float(self.quantiles_G.q50), "q95": float(self.quantiles_G.q95)},
            "tau_R": float(self.tau_R),
            "tau_H": float(self.tau_H),
            "b_c": self.b_c.tolist() if self.b_c is not None else None,
            "b_avg": float(self.b_avg),
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "CalibrationProfile":
        return cls(
            dataset_name=data["dataset_name"],
            clipping_bound_B=float(data["clipping_bound_B"]),
            scale_s=np.array(data["scale_s"], dtype=np.float64),
            harm_allowance_d=np.array(data["harm_allowance_d"], dtype=np.float64),
            quantiles_H=SignalQuantiles(q50=float(data["quantiles_H"]["q50"]), q95=float(data["quantiles_H"]["q95"])),
            quantiles_I=SignalQuantiles(q50=float(data["quantiles_I"]["q50"]), q95=float(data["quantiles_I"]["q95"])),
            quantiles_G=SignalQuantiles(q50=float(data["quantiles_G"]["q50"]), q95=float(data["quantiles_G"]["q95"])),
            tau_R=float(data["tau_R"]),
            tau_H=float(data["tau_H"]),
            b_c=np.array(data["b_c"], dtype=np.float64) if data.get("b_c") is not None else None,
            b_avg=float(data["b_avg"]),
        )

    def save(self, file_path) -> None:
        from twincred.utils.atomic_io import atomic_write_json
        atomic_write_json(file_path, self.to_dict())

    @classmethod
    def load(cls, file_path) -> "CalibrationProfile":
        import json
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)
