"""Baselines module for TwinCred-FL."""

from twincred.baselines.base import BaseFLBaseline
from twincred.baselines.fedavg import FedAvg
from twincred.baselines.trimmed_mean import CoordinatewiseTrimmedMean
from twincred.baselines.trustfed_ids import TrustFedIDS
from twincred.baselines.fl_twin import FLTwin

__all__ = [
    "BaseFLBaseline",
    "FedAvg",
    "CoordinatewiseTrimmedMean",
    "TrustFedIDS",
    "FLTwin",
]
