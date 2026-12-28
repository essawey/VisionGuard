"""Train one arm with one seed and grade it on validation.

Usage, from the repository folder:
    python -m phase1_baseline.train --arm a --seed 0 --data-root DATA --out OUT

The test split is not used here. It is kept for the final comparison.
"""
import argparse
import json
import platform
import subprocess
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import average_precision_score
from torch import nn
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

from data import BATCH_SIZE, IMAGE_SIZE, get_loader, set_seed
from evaluate import evaluate_model, predict
from phase1_baseline.models import ARMS, build_model

SPLIT_CSV = "splits/pcb1.csv"
# Arm B trains one layer on fixed features. At 1e-3 it was still far from trained
# after 60 epochs, so it gets a larger step. Arm C changes weights that are already
# good, so it gets a smaller step. Everything else is the same.
LEARNING_RATE = {"a": 1e-3, "b": 1e-2, "c": 1e-4}


def cache_resized(csv_path, data_root, cache_root):
    """Save a resized copy of every image and mask, so each epoch loads fast.

    The resize is the one in data.py and PNG loses nothing, so data.py returns
    the same pixels from the copy as from the originals.
    """
    done = Path(cache_root) / "done.txt"
    if done.exists():
        return
    print("making resized copies of the images (only the first time) ...", flush=True)
    table = pd.read_csv(csv_path)
    size = [IMAGE_SIZE, IMAGE_SIZE]
    for column, mode in (("image", InterpolationMode.BILINEAR), ("mask", InterpolationMode.NEAREST)):
        for name in table[column].dropna():
            target = Path(cache_root) / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(Path(data_root) / name) as im:
                if column == "image":
                    im = im.convert("RGB")
                # keep the original file name so the split file still works
                F.resize(im, size, interpolation=mode).save(target, format="PNG")
    done.write_text("complete\n")


def train_one_epoch(model, loader, loss_fn, optimiser, device):
    model.train()
    total = 0.0
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        labels = batch["label"].to(device, non_blocking=True)
        loss = loss_fn(model.logits(images), labels)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        total += loss.item() * len(labels)
    return total / len(loader.dataset)


def choose_threshold(labels, scores, miss_cost):
    """Threshold with the lowest cost, if a missed defect costs miss_cost false rejects."""
    best_cost, best_threshold = None, None
    for threshold in sorted(set(scores.tolist()), reverse=True):
        rejected = scores >= threshold
        missed = ((labels == 1) & ~rejected).sum()
        false_rejects = ((labels == 0) & rejected).sum()
        cost = miss_cost * missed + false_rejects
        if best_cost is None or cost < best_cost:
            best_cost, best_threshold = cost, threshold
    return best_threshold


def git_commit():
    result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True)
    return result.stdout.strip() or None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=sorted(ARMS), default="a")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--cache-root", help="default: DATA_ROOT with the image size added")
    parser.add_argument("--out", default="runs")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, help="default: LEARNING_RATE for the arm")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--miss-cost", type=float, default=10,
                        help="how many false rejects one missed defect costs")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.lr is None:
        args.lr = LEARNING_RATE[args.arm]

    out = Path(args.out) / f"arm_{args.arm}" / f"seed{args.seed}"
    if (out / "metrics.json").exists() and not args.overwrite:
        old_size = json.loads((out / "metrics.json").read_text())["settings"]["image_size"]
        if old_size != IMAGE_SIZE:
            raise SystemExit(f"{out} holds a result for {old_size} px images, but data.py now uses "
                             f"{IMAGE_SIZE} px. Choose a new --out folder for the new size.")
        print(f"{out} is already finished. Add --overwrite to train it again.")
        return
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").unlink(missing_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hardware = torch.cuda.get_device_name() if device == "cuda" else f"CPU {platform.machine()}"
    print(f"arm {args.arm}, seed {args.seed}, on {hardware}")

    cache = args.cache_root or f"{str(args.data_root).rstrip('/')}_{IMAGE_SIZE}"
    cache_resized(SPLIT_CSV, args.data_root, cache)

    set_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    train_loader = get_loader("train", SPLIT_CSV, cache, seed=args.seed)
    val_loader = get_loader("val", SPLIT_CSV, cache)

    model = build_model(args.arm).to(device)
    trained = [p for p in model.parameters() if p.requires_grad]
    # defects are rare in train, so each one counts more in the loss (602 / 59)
    counts = train_loader.dataset.rows["label"].value_counts()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(counts[0] / counts[1], device=device))
    optimiser = torch.optim.AdamW(trained, lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, args.epochs)

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    history, best = [], -1.0
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, train_loader, loss_fn, optimiser, device)
        schedule.step()
        labels, scores = predict(model, val_loader, device)
        pr_auc = float(average_precision_score(labels, scores))
        history.append({"epoch": epoch, "train_loss": loss, "val_pr_auc": pr_auc})
        mark = ""
        if pr_auc > best:
            best, mark = pr_auc, "  <- best so far"
            torch.save(model.state_dict(), out / "model.pt")
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(f"epoch {epoch:2}/{args.epochs}  loss {loss:.3f}  val PR-AUC {pr_auc:.3f}{mark}", flush=True)
    training_seconds = time.perf_counter() - start
    training_memory = torch.cuda.max_memory_allocated() / 1024**2 if device == "cuda" else None

    # grade the best epoch, with a threshold chosen on validation
    model.load_state_dict(torch.load(out / "model.pt", map_location=device, weights_only=True))
    labels, scores = predict(model, val_loader, device)
    threshold = choose_threshold(labels, scores, args.miss_cost)
    pd.DataFrame({"image": val_loader.dataset.rows["image"], "label": labels.astype(int),
                  "score": scores}).to_csv(out / "val_scores.csv", index=False)
    results = {
        "arm": args.arm, "seed": args.seed, "split": "val",
        **evaluate_model(model, val_loader, threshold, device),
        "best_epoch": max(history, key=lambda row: row["val_pr_auc"])["epoch"],
        "training_seconds": training_seconds,
        "peak_training_memory_mb": training_memory,
        "parameters": sum(p.numel() for p in model.parameters()),
        "trained_parameters": sum(p.numel() for p in trained),
        "hardware": hardware, "torch": torch.__version__, "commit": git_commit(),
        "settings": {"epochs": args.epochs, "lr": args.lr, "weight_decay": args.weight_decay,
                     "batch_size": BATCH_SIZE, "image_size": IMAGE_SIZE, "miss_cost": args.miss_cost},
    }
    # written last, so this file means the run is complete
    (out / "metrics.json").write_text(json.dumps(results, indent=2))

    print(f"\nbest epoch {results['best_epoch']}: PR-AUC {results['pr_auc']:.3f}, AUROC {results['auroc']:.3f}")
    print(f"at threshold {threshold:.3f}: {results['tp']} of {results['tp'] + results['fn']} defects found, "
          f"{results['fp']} of {results['fp'] + results['tn']} good boards rejected")
    print(f"training {training_seconds / 60:.1f} min, {results['parameters']:,} parameters "
          f"({results['trained_parameters']:,} trained), "
          f"{results['latency_ms']:.1f} ms per image")
    print(f"saved in {out}")


if __name__ == "__main__":
    main()
