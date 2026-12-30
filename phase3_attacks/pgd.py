"""Projected Gradient Descent (Task 04-D), with the L-infinity and the L2 norm.

PGD takes many small steps. After each step it goes back inside the budget and
inside [0, 1]. It starts at a random point and keeps the worst image that it saw.
"""
import torch

from phase3_attacks.fgsm import image_gradient, wrong_direction


def l2_length(d):
    return d.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, 1, 1, 1)


def project(d, eps, norm):
    """Bring the change d back inside the budget."""
    if norm == "linf":
        return d.clamp(-eps, eps)
    return d * (eps / l2_length(d)).clamp(max=1)


def random_start(x, eps, norm):
    if norm == "linf":
        return torch.empty_like(x).uniform_(-eps, eps)
    d = torch.randn_like(x)
    size = torch.rand(len(x), 1, 1, 1, device=x.device)
    return d / l2_length(d) * eps * size


def pgd(model, x, y, eps, steps=10, restarts=1, norm="linf", step_size=None):
    """Return the worst image found for each photo.

    eps: L-infinity budget per pixel (such as 4 / 255), or the L2 length of the full change.
    step_size: 2.5 * eps / steps by default, so the attack can cross the budget.
    """
    if norm not in ("linf", "l2"):
        raise ValueError(f"unknown norm: {norm}")
    step_size = step_size or 2.5 * eps / steps
    with torch.no_grad():
        worst, worst_value = x.clone(), wrong_direction(model, x, y)

    def keep_worst(candidate, value):
        nonlocal worst, worst_value
        better = value > worst_value
        worst = torch.where(better.view(-1, 1, 1, 1), candidate, worst)
        worst_value = torch.where(better, value, worst_value)

    for _ in range(restarts):
        x_adv = (x + random_start(x, eps, norm)).clamp(0, 1)
        for _ in range(steps):
            gradient, value = image_gradient(model, x_adv, y)
            keep_worst(x_adv, value)
            step = gradient.sign() if norm == "linf" else gradient / l2_length(gradient)
            # first the budget, then [0, 1]. The clip only makes the change smaller
            x_adv = (x + project(x_adv + step_size * step - x, eps, norm)).clamp(0, 1).detach()
        with torch.no_grad():
            keep_worst(x_adv, wrong_direction(model, x_adv, y))
    return worst.detach()
