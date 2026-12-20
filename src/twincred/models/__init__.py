"""Models module for TwinCred-FL."""

from twincred.models.base import BaseIDSModel
from twincred.models.cnn1d import Compact1DCNN
from twincred.models.mlp import BaselineMLP

__all__ = ["BaseIDSModel", "Compact1DCNN", "BaselineMLP"]
