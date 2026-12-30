"""Checks for the attack code. Run from the repository folder: python -m pytest phase3_attacks -q

They need no photos and no team files.
"""
import pytest
import torch
from torch import nn

from phase3_attacks.fgsm import fgsm, wrong_direction
from phase3_attacks.own_models import SmallCNN
from phase3_attacks.pgd import pgd


class Linear(nn.Module):
    """A model for which the best attack is known: every pixel moves by eps."""

    def __init__(self):
        super().__init__()
        self.weight = torch.linspace(-1, 1, 3 * 8 * 8)

    def logits(self, x):
        return x.flatten(1) @ self.weight


@pytest.fixture
def batch():
    torch.manual_seed(0)
    return torch.rand(6, 3, 8, 8), torch.tensor([1.0, 0, 1, 0, 1, 0])


@pytest.mark.parametrize("eps", [1 / 255, 8 / 255])
def test_linf_attacks_stay_inside_the_budget(batch, eps):
    x, y = batch
    model = SmallCNN().eval()
    small = nn.functional.interpolate(x, size=32)
    for x_adv in (fgsm(model, small, y, eps), pgd(model, small, y, eps, steps=5, restarts=2)):
        assert (x_adv - small).abs().max() <= eps + 1e-6
        assert x_adv.min() >= 0 and x_adv.max() <= 1


def test_l2_attack_stays_inside_the_budget(batch):
    x, y = batch
    x_adv = pgd(Linear(), x, y, 0.5, steps=10, norm="l2")
    assert (x_adv - x).flatten(1).norm(dim=1).max() <= 0.5 + 1e-5
    assert x_adv.min() >= 0 and x_adv.max() <= 1


def test_fgsm_and_pgd_find_the_known_best_attack(batch):
    x, y = batch
    x = 0.3 + 0.4 * x  # far from 0 and 1, so the clip changes nothing
    model, eps = Linear(), 4 / 255
    best = wrong_direction(model, x, y) + eps * model.weight.abs().sum()
    assert torch.allclose(wrong_direction(model, fgsm(model, x, y, eps), y), best, atol=1e-4)
    assert torch.allclose(wrong_direction(model, pgd(model, x, y, eps), y), best, atol=1e-4)


def test_attack_goes_the_right_way(batch):
    x, y = batch
    model = Linear()
    change = model.logits(fgsm(model, x, y, 4 / 255)) - model.logits(x)
    assert (change[y == 1] < 0).all()  # a defect looks more normal
    assert (change[y == 0] > 0).all()  # a good board looks more defective


def test_pgd_is_never_weaker_than_the_clean_image(batch):
    x, y = batch
    model = Linear()
    assert (wrong_direction(model, pgd(model, x, y, 1e-6, steps=1), y) >= wrong_direction(model, x, y)).all()


def test_unknown_norm_is_refused(batch):
    with pytest.raises(ValueError):
        pgd(Linear(), *batch, 0.1, norm="l1")
