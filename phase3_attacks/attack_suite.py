"""One command that attacks any model of the team (Task 04-F).

    python -m phase3_attacks.attack_suite --checkpoint team/models/v1.0 --split test --data-root data

--checkpoint is the folder of a released model (config.json and model.pt).
The suite grades clean photos, random noise, FGSM and PGD at 1, 2, 4 and 8 / 255.
The threshold of the model is never changed under attack.
Results: phase3_attacks/results/suite_NAME_SPLIT.csv
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import torch

from phase3_attacks.common import best_device, grade, load_model, load_photos, run_attack, scores_of
from phase3_attacks.fgsm import fgsm
from phase3_attacks.pgd import pgd

RESULTS = Path("phase3_attacks/results")
BUDGETS = (1, 2, 4, 8)  # out of 255
PGD_STEPS = 10


def random_noise(model, x, y, eps):
    """Control: every pixel moves by eps in a random direction. This is not an attack."""
    return (x + eps * torch.randn_like(x).sign()).clamp(0, 1)


def standard_attacks():
    """Name, budget, function for each row of the suite."""
    for name, attack in (("noise", random_noise), ("FGSM", fgsm),
                         (f"PGD-{PGD_STEPS}", lambda m, x, y, eps: pgd(m, x, y, eps, steps=PGD_STEPS))):
        for budget in BUDGETS:
            yield name, budget, lambda m, x, y, a=attack, e=budget / 255: a(m, x, y, e)


def check_budget(images, attacked, eps):
    """Stop if an attack breaks the threat model."""
    assert (attacked - images).abs().max() <= eps + 1e-5, "the change is larger than the budget"
    assert attacked.min() >= 0 and attacked.max() <= 1, "pixels outside [0, 1]"


def run_suite(model, config, images, labels, device, seed=0):
    rows = [{"attack": "clean", "eps_255": 0, **grade(labels, scores_of(model, images, device), config)}]
    for name, budget, attack in standard_attacks():
        torch.manual_seed(seed)
        attacked = run_attack(attack, model, images, labels, device)
        check_budget(images, attacked, budget / 255)
        rows.append({"attack": name, "eps_255": budget,
                     **grade(labels, scores_of(model, attacked, device), config)})
        print(f"{name:7} {budget}/255  recall {rows[-1]['recall']:.2f}  "
              f"good boards rejected {rows[-1]['false_reject_rate']:.2f}", flush=True)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, help="folder of a released model")
    parser.add_argument("--split", choices=["val", "test"], default="val",
                        help="use val to develop or tune, and test only for the final results")
    parser.add_argument("--data-root", default="data", help="folder that holds pcb1/")
    parser.add_argument("--device", default=best_device())
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    model, config = load_model(args.checkpoint, args.device)
    images, labels, _ = load_photos(args.split, args.data_root)
    print(f"{args.checkpoint} on {args.split}: {len(images)} photos, threshold {config['threshold']:.4f}")
    start = time.time()
    table = run_suite(model, config, images, labels, args.device, args.seed)
    name = Path(args.checkpoint).name
    table.insert(0, "model", name)
    table.insert(1, "split", args.split)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / f"suite_{name}_{args.split}.csv"
    table.to_csv(path, index=False)
    print(table[["attack", "eps_255", "recall", "false_accept_rate", "false_reject_rate", "auroc"]].round(3).to_string(index=False))
    print(f"saved {path} in {time.time() - start:.0f} s on {args.device}")


if __name__ == "__main__":
    main()
