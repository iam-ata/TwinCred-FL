"""
Unit tests for adversary attack implementations.
Covers sign-flip, Gaussian noise, label-flipping with sampling without replacement,
update amplification, and true white-box model replacement.
"""

import pytest
import torch
from twincred.attacks.sign_flip import SignFlipAttack
from twincred.attacks.noise import GaussianNoiseAttack
from twincred.attacks.label_flip import LabelFlipPoisoner
from twincred.attacks.model_replacement import ModelReplacementAttack
from twincred.attacks.amplification import UpdateAmplificationAttack


def test_sign_flip_attack():
    u = torch.tensor([1.0, -2.0, 3.0])
    attack = SignFlipAttack(scale=1.5)
    perturbed = attack.perturb_update(u, client_id=1, round_idx=0)
    assert torch.allclose(perturbed, torch.tensor([-1.5, 3.0, -4.5]))


def test_gaussian_noise_attack():
    u = torch.tensor([1.0, 1.0, 1.0, 1.0])
    attack = GaussianNoiseAttack(noise_ratio=0.5, master_seed=42)
    perturbed = attack.perturb_update(u, client_id=1, round_idx=0)
    assert perturbed.shape == u.shape
    assert not torch.allclose(perturbed, u)


def test_label_flip_poisoner_full():
    labels = torch.tensor([0, 1, 1, 2, 0])
    mapping = {1: 0} # flip class 1 to 0
    poisoner = LabelFlipPoisoner(mapping=mapping, flip_ratio=1.0)
    poisoned = poisoner.poison_labels(labels, client_id=1, round_idx=0)
    assert torch.equal(poisoned, torch.tensor([0, 0, 0, 2, 0]))
    assert poisoner.last_flip_audit["total_flipped"] == 2


def test_label_flip_poisoner_partial_50_percent():
    # 10 samples of class 1
    labels = torch.tensor([1] * 10 + [0] * 5)
    mapping = {1: 0}
    poisoner = LabelFlipPoisoner(mapping=mapping, flip_ratio=0.50, base_seed=123)
    poisoned = poisoner.poison_labels(labels, client_id=1, round_idx=0)
    
    # Exactly 5 of the 10 class-1 samples must be flipped
    n_flipped = (poisoned[:10] == 0).sum().item()
    assert n_flipped == 5
    assert (poisoned[10:] == 0).sum().item() == 5 # untouched
    assert poisoner.last_flip_audit["total_flipped"] == 5


def test_update_amplification_attack():
    u = torch.tensor([1.0, 2.0])
    attack = UpdateAmplificationAttack(scale_factor=3.0)
    perturbed = attack.perturb_update(u, client_id=1, round_idx=0)
    assert torch.allclose(perturbed, torch.tensor([3.0, 6.0]))


def test_true_model_replacement_equation():
    """
    Verifies Eq 8.5:
    v* = (Delta* - sum_{j not in M} w_j * u_j) / sum_{i in M} w_i
    When combined: sum_{j not in M} w_j * u_j + sum_{i in M} w_i * v* == Delta*
    """
    Delta_star = torch.tensor([10.0, -5.0, 2.0])
    honest_updates = {
        0: torch.tensor([1.0, 0.5, 0.2]),
        1: torch.tensor([0.8, -0.2, 0.1]),
    }
    weights = {
        0: 0.3,
        1: 0.3,
        2: 0.2,
        3: 0.2,
    }
    attacker_ids = [2, 3] # total attacker weight = 0.4

    attack = ModelReplacementAttack(target_displacement=Delta_star, attacker_ids=attacker_ids)
    v_star = attack.compute_coordinated_replacement(
        honest_updates=honest_updates,
        aggregation_weights=weights,
        attacker_ids=attacker_ids,
    )

    # Prove server aggregate produces exact Delta_star
    agg = (
        weights[0] * honest_updates[0]
        + weights[1] * honest_updates[1]
        + weights[2] * v_star
        + weights[3] * v_star
    )
    assert torch.allclose(agg, Delta_star, atol=1e-5)
