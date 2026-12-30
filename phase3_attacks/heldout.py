"""Held-out adaptive attacks (Task 04-I). DO NOT use them to train or tune a defense.

    python -m phase3_attacks.heldout --checkpoint team/models/v2.0 --split test --data-root data

Phase 4 already used PGD with up to 50 steps and 3 starts, always with the L-infinity norm.
So this set has attacks that the defense has not seen:
- PGD with 100 steps and 5 random starts
- PGD with the L2 norm, 50 steps and 3 random starts
- the Square attack, which uses no gradient
- PGD, then saved as an 8-bit picture, as a real attacker has to do
Results: phase3_attacks/results/heldout_NAME_SPLIT.csv
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from phase3_attacks.attack_suite import RESULTS, check_budget
from phase3_attacks.common import best_device, grade, load_model, load_photos, run_attack, scores_of
from phase3_attacks.pgd import pgd
from phase3_attacks.square import square_attack


def pgd_8bit(model, x, y, eps):
    """The photos have 8-bit pixels and eps is a whole step, so rounding stays inside the budget."""
    return (pgd(model, x, y, eps, steps=10) * 255).round() / 255


# name, norm, budget (out of 255 for linf, length for l2), attack
HELD_OUT = [
    ("PGD-100 x5", "linf", 2, lambda m, x, y, e: pgd(m, x, y, e, steps=100, restarts=5)),
    ("PGD-100 x5", "linf", 4, lambda m, x, y, e: pgd(m, x, y, e, steps=100, restarts=5)),
    ("PGD-L2-50 x3", "l2", 0.5, lambda m, x, y, e: pgd(m, x, y, e, steps=50, restarts=3, norm="l2")),
    ("PGD-L2-50 x3", "l2", 1.0, lambda m, x, y, e: pgd(m, x, y, e, steps=50, restarts=3, norm="l2")),
    ("PGD-L2-50 x3", "l2", 2.0, lambda m, x, y, e: pgd(m, x, y, e, steps=50, restarts=3, norm="l2")),
    ("Square-1000", "linf", 4, square_attack),
    ("PGD-10 8-bit", "linf", 4, pgd_8bit),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--device", default=best_device())
    args = parser.parse_args()

    model, config = load_model(args.checkpoint, args.device)
    images, labels, _ = load_photos(args.split, args.data_root)
    name, rows = Path(args.checkpoint).name, []
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"heldout_{name}_{args.split}.csv"
    for attack_name, norm, budget, attack in HELD_OUT:
        start = time.time()
        torch.manual_seed(1)
        eps = budget / 255 if norm == "linf" else budget
        attacked = run_attack(lambda m, x, y: attack(m, x, y, eps), model, images, labels, args.device)
        if norm == "linf":
            check_budget(images, attacked, eps)
        else:
            assert (attacked - images).flatten(1).norm(dim=1).max() <= eps + 1e-3
        rows.append({"model": name, "split": args.split, "attack": attack_name, "norm": norm, "budget": budget,
                     **grade(labels, scores_of(model, attacked, args.device), config)})
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"{attack_name:13} {norm} {budget}: recall {rows[-1]['recall']:.2f}, good boards rejected "
              f"{rows[-1]['false_reject_rate']:.2f}  ({time.time() - start:.0f} s)", flush=True)
    print("saved", path)


if __name__ == "__main__":
    main()
