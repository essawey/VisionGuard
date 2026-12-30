"""A simple black-box attack: random squares, no gradient (held-out set, Task 04-I).

It is a short version of the Square Attack (Andriushchenko et al., 2020). It only asks
the model for its score. If it beats PGD, the model hides its gradient and the PGD
results are too good.
"""
import torch

from phase3_attacks.fgsm import wrong_direction


@torch.no_grad()
def square_attack(model, x, y, eps, queries=1000):
    n, _, height, width = x.shape
    # start: vertical stripes, one random sign for each column and colour
    signs = torch.randint(0, 2, (n, 3, 1, width), device=x.device) * 2.0 - 1
    best = (x + eps * signs).clamp(0, 1)
    value = wrong_direction(model, best, y)
    clean = wrong_direction(model, x, y)
    keep = value > clean
    best, value = torch.where(keep.view(-1, 1, 1, 1), best, x), torch.maximum(value, clean)
    for i in range(queries):
        share = 0.1 * 0.5 ** (6 * i / queries)  # the squares become smaller
        side = max(3, int((share * height * width) ** 0.5))
        trial = best.clone()
        rows = torch.randint(0, height - side + 1, (n,)).tolist()
        columns = torch.randint(0, width - side + 1, (n,)).tolist()
        colours = torch.randint(0, 2, (n, 3, 1, 1), device=x.device) * 2.0 - 1
        for k, (r, c) in enumerate(zip(rows, columns)):
            area = (k, slice(None), slice(r, r + side), slice(c, c + side))
            trial[area] = (x[area] + eps * colours[k]).clamp(0, 1)
        new = wrong_direction(model, trial, y)
        better = new > value
        best = torch.where(better.view(-1, 1, 1, 1), trial, best)
        value = torch.where(better, new, value)
    return best
