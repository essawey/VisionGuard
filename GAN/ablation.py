"""Train the detectors of the GAN ablation (Task 03-F): G0, G1 and G2 with seeds 0, 1 and 2.

    python -m GAN.ablation --arm G2 --seed 0 --data-root data

G0: real photos only
G1: real photos + the ordinary transforms of data.py (flips, brightness)
G2: G1 + the 66 accepted GAN images

The recipe is the reference recipe of CONTRACT.md. Every arm gets the same compute:
each epoch shows as many images as there are real training photos, so all arms make the
same number of weight updates. The test split is not used here.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score
from torch import nn

from data import set_seed
from phase1_baseline.models import build_model
from phase3_attacks.common import best_device, load_photos, scores_of
from phase3_attacks.train_own import augment, lowest_cost_threshold

ARMS = {"G0": {"transforms": False, "gan": False},
        "G1": {"transforms": True, "gan": False},
        "G2": {"transforms": True, "gan": True}}
EPOCHS, LEARNING_RATE, BATCH = 20, 1e-4, 32
ACCEPTED = Path("GAN/generated_samples/synthetic/epoch_1000_seed42/accepted")
RUNS = Path("GAN/runs/ablation")


def load_accepted():
    """The accepted GAN images as one tensor in [0, 1]. All of them count as defects."""
    files = sorted(ACCEPTED.glob("*.png"))
    if not files:
        raise SystemExit(f"no images in {ACCEPTED}")
    return torch.stack([torch.from_numpy(np.array(Image.open(f).convert("RGB"))).permute(2, 0, 1)
                        for f in files]).float() / 255


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--device", default=best_device())
    args = parser.parse_args()
    arm = ARMS[args.arm]

    x_train, y_train, _ = load_photos("train", args.data_root)
    x_val, y_val, _ = load_photos("val", args.data_root)
    images_per_epoch = len(x_train)
    if arm["gan"]:
        fake = load_accepted()
        x_train = torch.cat([x_train, fake])
        y_train = torch.cat([y_train, torch.ones(len(fake), dtype=y_train.dtype)])

    set_seed(args.seed)
    model = build_model("c").to(args.device)
    weight = (y_train == 0).sum() / (y_train == 1).sum()  # normal / defect images of this arm
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight.float().to(args.device))
    optimiser = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=LEARNING_RATE, weight_decay=1e-4)
    out = RUNS / args.arm / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)
    history, best, updates, start = [], -1, 0, time.time()
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0
        for index in torch.randperm(len(x_train))[:images_per_epoch].split(BATCH):
            x = augment(x_train[index]) if arm["transforms"] else x_train[index]
            loss = loss_fn(model.logits(x.to(args.device)), y_train[index].float().to(args.device))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            updates += 1
            total += loss.item() * len(index)
        model.eval()
        pr_auc = float(average_precision_score(y_val.numpy(), scores_of(model, x_val, args.device).numpy()))
        history.append({"epoch": epoch, "train_loss": total / images_per_epoch, "val_pr_auc": pr_auc})
        if pr_auc > best:
            best, best_epoch = pr_auc, epoch
            torch.save({k: v.cpu() for k, v in model.state_dict().items()}, out / "model.pt")
    model.load_state_dict(torch.load(out / "model.pt", weights_only=True))
    threshold = lowest_cost_threshold(y_val, scores_of(model.to(args.device), x_val, args.device))
    config = {"arm": args.arm, "seed": args.seed, "threshold": threshold, "best_epoch": best_epoch,
              "val_pr_auc": best, "epochs": EPOCHS, "updates": updates, "lr": LEARNING_RATE,
              "batch_size": BATCH, "real_images": images_per_epoch,
              "gan_images": len(x_train) - images_per_epoch, "pos_weight": float(weight),
              "device": args.device, "training_seconds": round(time.time() - start, 1)}
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    print(json.dumps(config), flush=True)


if __name__ == "__main__":
    main()
