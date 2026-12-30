"""Train the target or the surrogate (Task 04-B).

Usage: python -m phase3_attacks.train_own target --data-root data
The recipe is the reference recipe of CONTRACT.md. The surrogate starts from random
weights, so it gets a larger learning rate and more epochs. The test split is not used.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn

from phase3_attacks.common import SPLIT_CSV, best_device, load_photos, scores_of
from phase3_attacks.own_models import build

SETTINGS = {"target": {"epochs": 20, "lr": 1e-4}, "surrogate": {"epochs": 60, "lr": 1e-3}}
MISS_COST = 10  # one missed defect costs as much as 10 false rejects, as in v1.0


def augment(x):
    """The augmentation of data.py: random flips and brightness from 0.9 to 1.1."""
    n = len(x)
    x = torch.where(torch.rand(n, 1, 1, 1) < 0.5, x.flip(3), x)
    x = torch.where(torch.rand(n, 1, 1, 1) < 0.5, x.flip(2), x)
    return (x * (0.9 + 0.2 * torch.rand(n, 1, 1, 1))).clamp(0, 1)


def lowest_cost_threshold(labels, scores):
    def cost(t):
        rejected = scores >= t
        return MISS_COST * ((labels == 1) & ~rejected).sum() + ((labels == 0) & rejected).sum()
    return min(sorted(set(scores.tolist()), reverse=True), key=lambda t: int(cost(t)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=SETTINGS)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=best_device())
    args = parser.parse_args()
    from data import set_seed
    from sklearn.metrics import average_precision_score

    settings = SETTINGS[args.name]
    x_train, y_train, _ = load_photos("train", args.data_root)
    x_val, y_val, _ = load_photos("val", args.data_root)
    set_seed(args.seed)
    model = build(args.name).to(args.device)
    weight = (y_train == 0).sum() / (y_train == 1).sum()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight.to(args.device))
    trained = [p for p in model.parameters() if p.requires_grad]
    optimiser = torch.optim.AdamW(trained, lr=settings["lr"], weight_decay=1e-4)

    out = Path("phase3_attacks/models") / args.name
    out.mkdir(parents=True, exist_ok=True)
    history, best = [], -1
    for epoch in range(1, settings["epochs"] + 1):
        model.train()
        total = 0
        for index in torch.randperm(len(x_train)).split(32):
            loss = loss_fn(model.logits(augment(x_train[index]).to(args.device)), y_train[index].to(args.device))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(index)
        model.eval()
        pr_auc = float(average_precision_score(y_val.numpy(), scores_of(model, x_val, args.device).numpy()))
        history.append({"epoch": epoch, "train_loss": total / len(x_train), "val_pr_auc": pr_auc})
        print(f"epoch {epoch:2}  loss {total / len(x_train):.3f}  val PR-AUC {pr_auc:.3f}", flush=True)
        if pr_auc > best:
            best, best_epoch = pr_auc, epoch
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "model.pt")

    model.load_state_dict(torch.load(out / "model.pt", weights_only=True))
    threshold = lowest_cost_threshold(y_val, scores_of(model.to(args.device), x_val, args.device))
    config = {"version": f"phase3-{args.name}", "own_model": args.name, "image_size": 224, "seed": args.seed,
              "threshold": threshold, "threshold_rule": "lowest cost on validation, one missed defect = 10 false rejects",
              "split": str(SPLIT_CSV.name), "best_epoch": best_epoch, "val_pr_auc": best, **settings}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    print("saved", out)


if __name__ == "__main__":
    main()
