"""Transfer attack (Task 04-E): attack model A, then show the same photos to model B.

    python -m phase3_attacks.transfer --data-root data

This is the black-box attacker: no access to the weights of the victim.
Results: phase3_attacks/results/transfer_test.csv
"""
import argparse
from pathlib import Path

import pandas as pd
import torch

from phase3_attacks.attack_suite import RESULTS
from phase3_attacks.common import TEAM, best_device, grade, load_model, load_photos, run_attack, scores_of
from phase3_attacks.pgd import pgd

OWN, RELEASED = "phase3_attacks/models", TEAM / "models"
SOURCES = [f"{OWN}/surrogate", f"{OWN}/target", f"{RELEASED}/v1.0"]
VICTIMS = [f"{OWN}/target", f"{RELEASED}/v1.0", f"{RELEASED}/v2.0"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sources", nargs="+", default=SOURCES)
    parser.add_argument("--victims", nargs="+", default=VICTIMS)
    parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--device", default=best_device())
    args = parser.parse_args()

    images, labels, _ = load_photos(args.split, args.data_root)
    victims = {Path(v).name: load_model(v, args.device) for v in args.victims}
    rows = [{"source": "none (clean)", "victim": name, "eps_255": 0,
             **grade(labels, scores_of(model, images, args.device), config)}
            for name, (model, config) in victims.items()]
    for source in args.sources:
        model, _ = load_model(source, args.device)
        for budget in (4, 8):
            torch.manual_seed(0)
            attacked = run_attack(lambda m, x, y: pgd(m, x, y, budget / 255, steps=10),
                                  model, images, labels, args.device)
            for name, (victim, config) in victims.items():
                if name != Path(source).name:  # the same model would be a white-box attack
                    rows.append({"source": Path(source).name, "victim": name, "eps_255": budget,
                                 **grade(labels, scores_of(victim, attacked, args.device), config)})
    table = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    table.to_csv(RESULTS / f"transfer_{args.split}.csv", index=False)
    print(table[["source", "victim", "eps_255", "recall", "false_reject_rate", "auroc"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
