"""Adversary and Byzantine attack module for TwinCred-FL."""

from twincred.attacks.base import BaseAttack
from twincred.attacks.sign_flip import SignFlipAttack
from twincred.attacks.noise import GaussianNoiseAttack
from twincred.attacks.label_flip import LabelFlipPoisoner
from twincred.attacks.model_replacement import ModelReplacementAttack
from twincred.attacks.amplification import UpdateAmplificationAttack

__all__ = [
    "BaseAttack",
    "SignFlipAttack",
    "GaussianNoiseAttack",
    "LabelFlipPoisoner",
    "ModelReplacementAttack",
    "UpdateAmplificationAttack",
]
