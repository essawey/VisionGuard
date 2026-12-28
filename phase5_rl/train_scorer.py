"""Adapt the Phase 1 model to single tiles and grade it on validation (Task 07-A).

Usage, from the repository folder:
    python -m phase5_rl.train_scorer --data-root DATA --out OUT

It starts from models/v1.0, trains seeds 0, 1 and 2 on crops of the training boards, then
copies the best seed to phase5_rl/scorer. models/v1.0 is not changed. The test split is
not used.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from data import SEEDS, set_seed
from evaluate import detection_metrics
from phase1_baseline.release import file_hash, load_release
from phase1_baseline.train import SPLIT_CSV, choose_threshold, git_commit
from phase5_rl.tiles import (CLEAR_DEFECT, CORNERS, HEIGHT, TILE_SIZE, TILES, WIDTH, cut_patch, cut_tile,
                             load_split, tile_labels)

START_FROM = "models/v1.0"
LEARNING_RATE, WEIGHT_DECAY, BATCH_SIZE = 1e-4, 1e-4, 48
PATCHES_PER_EPOCH = 1152
MAX_SHIFT = 24  # training crops lie up to this many pixels away from their tile
MISS_COST = 10  # the same as in phase1_baseline/threshold_note.md


class PatchSampler:
    """Random training crops, a third of each kind:

    1. a defect,
    2. a clean part of a defective board,
    3. any part of a good board.
    Kind 2 matters: most defective boards were photographed with the pins down and most good
    ones with the pins up. Without it, the model could learn the direction, not the defect.
    """

    def __init__(self, boards, masks, seed):
        self.boards, self.masks = boards, masks
        self.random = np.random.default_rng(seed)
        has_defect = masks.any(dim=(1, 2)).numpy()
        self.defective, self.good = np.flatnonzero(has_defect), np.flatnonzero(~has_defect)

    def corner(self, kind, i):
        """Top left corner of a crop near one of the tiles. None if this board has no such crop."""
        for _ in range(200):
            top, left = CORNERS[self.random.integers(TILES)] + self.random.integers(-MAX_SHIFT, MAX_SHIFT + 1, 2)
            top, left = np.clip(top, 0, HEIGHT - TILE_SIZE), np.clip(left, 0, WIDTH - TILE_SIZE)
            pixels = self.masks[i, top:top + TILE_SIZE, left:left + TILE_SIZE].sum()
            if (pixels >= CLEAR_DEFECT) if kind == 0 else (pixels == 0):
                return top, left
        return None

    def batch(self):
        patches, labels = [], []
        for n in range(BATCH_SIZE):
            kind = n % 3
            corner = None
            while corner is None:
                i = self.random.choice(self.good if kind == 2 else self.defective)
                corner = self.corner(kind, i)
            patch = cut_patch(self.boards[i], *corner)
            # the same changes as in data.py
            if self.random.random() < 0.5:
                patch = patch.flip(2)
            if self.random.random() < 0.5:
                patch = patch.flip(1)
            patches.append((patch * self.random.uniform(0.9, 1.1)).clamp(0, 1))
            labels.append(float(kind == 0))
        return torch.stack(patches), torch.tensor(labels)


def set_train_mode(model):
    """Train the weights, but keep every batch norm average as it is in v1.0.

    A third of the training crops show a defect, unlike real tiles. Batch norm would
    remember that mix and behave differently after training.
    """
    model.train()
    for layer in model.modules():
        if isinstance(layer, nn.BatchNorm2d):
            layer.eval()


def train_seed(seed, sampler, epochs, device, start_from=START_FROM):
    """Train one scorer. The last epoch is kept, so validation only sets the threshold."""
    set_seed(seed)
    torch.backends.cudnn.deterministic = True
    model, _ = load_release(start_from, device)
    trained = [p for p in model.parameters() if p.requires_grad]  # layer4 and the head
    optimiser = torch.optim.AdamW(trained, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    steps = PATCHES_PER_EPOCH // BATCH_SIZE
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs * steps)
    loss_fn = nn.BCEWithLogitsLoss()
    set_train_mode(model)
    history = []
    for epoch in range(1, epochs + 1):
        total = 0.0
        for _ in range(steps):
            patches, labels = sampler.batch()
            loss = loss_fn(model.logits(patches.to(device)), labels.to(device))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item() / steps
        history.append({"epoch": epoch, "train_loss": total})
        if epoch % 5 == 0 or epoch == epochs:
            print(f"seed {seed}  epoch {epoch}/{epochs}  loss {total:.3f}", flush=True)
    return model.eval(), history


@torch.no_grad()
def score_all_tiles(model, boards, device):
    """Score of every tile of every board, [boards, 9]."""
    return np.stack([model(torch.stack([cut_tile(board, t) for t in range(TILES)]).to(device)).cpu().numpy()
                     for board in boards])


def grade(scores, labels, defective):
    """Grade the tiles, and the boards when all 9 tiles are seen and the highest score counts."""
    clear = labels >= 0
    board_scores = scores.max(axis=1)
    threshold = choose_threshold(defective, board_scores, MISS_COST)
    boards = detection_metrics(defective, board_scores, threshold)
    found = scores >= threshold
    return {
        "tile_pr_auc": float(average_precision_score(labels[clear], scores[clear])),
        "tile_auroc": float(roc_auc_score(labels[clear], scores[clear])),
        "threshold": float(threshold),
        "defect_tiles_found": int(found[labels == 1].sum()), "defect_tiles": int((labels == 1).sum()),
        "clean_tiles_flagged": int(found[labels == 0].sum()), "clean_tiles": int((labels == 0).sum()),
        "board_pr_auc": boards["pr_auc"], "defects_found": boards["tp"],
        "defective_boards": boards["tp"] + boards["fn"],
        "good_boards_rejected": boards["fp"], "good_boards": boards["fp"] + boards["tn"],
    }


def tile_table(rows, scores, labels):
    """One row per tile, for checking by hand."""
    table = rows[["image", "defect_type"]].loc[rows.index.repeat(TILES)].reset_index(drop=True)
    table["tile"] = np.tile(np.arange(TILES), len(rows))
    table["tile_label"] = labels.ravel()
    table["score"] = scores.ravel()
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--out", required=True, help="folder for all seeds")
    parser.add_argument("--keep", default="phase5_rl/scorer", help="folder for the chosen seed")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    keep = Path(args.keep)
    if keep.exists():
        raise SystemExit(f"{keep} already exists, so nothing was trained or changed.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hardware = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    print(f"training on {hardware}\nloading the boards ...", flush=True)
    _, train_boards, train_masks = load_split(SPLIT_CSV, args.data_root, "train")
    rows, boards, masks = load_split(SPLIT_CSV, args.data_root, "val")
    labels = torch.stack([tile_labels(mask) for mask in masks]).numpy()
    defective = rows["label"].to_numpy()

    # v1.0 has only ever seen whole boards, so this shows why it has to be adapted
    v1, _ = load_release(START_FROM, device)
    results = [{"model": "v1.0, not adapted", "seed": 0,
                **grade(score_all_tiles(v1, boards, device), labels, defective)}]
    for seed in args.seeds:
        out = Path(args.out) / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        model, history = train_seed(seed, PatchSampler(train_boards, train_masks, seed), args.epochs, device)
        seconds = time.perf_counter() - start
        scores = score_all_tiles(model, boards, device)
        result = {"model": "tile scorer", "seed": seed, **grade(scores, labels, defective)}
        results.append(result)
        torch.save(model.state_dict(), out / "model.pt")
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        tile_table(rows, scores, labels).to_csv(out / "val_tiles.csv", index=False)
        (out / "config.json").write_text(json.dumps({
            "task": "07-A tile scorer", "arm": "c", "start_from": START_FROM, "seed": seed,
            "model_sha256": file_hash(out / "model.pt"),
            "board_height": HEIGHT, "board_width": WIDTH, "tile_size": TILE_SIZE, "tile_corners": CORNERS,
            "clear_defect_pixels": CLEAR_DEFECT, "threshold": result["threshold"],
            "threshold_rule": "lowest cost on validation when a board's score is its highest tile "
                              f"score, one missed defect = {MISS_COST} false rejects",
            "training": {"epochs": args.epochs, "patches_per_epoch": PATCHES_PER_EPOCH,
                         "batch_size": BATCH_SIZE, "lr": LEARNING_RATE,
                         "weight_decay": WEIGHT_DECAY, "seconds": seconds},
            "hardware": hardware, "torch": torch.__version__, "commit": git_commit(),
            "validation": result}, indent=2) + "\n")

    summary = pd.DataFrame(results)
    best = max(results[1:], key=lambda r: r["tile_pr_auc"])["seed"]
    shutil.copytree(Path(args.out) / f"seed{best}", keep)
    summary.to_csv(keep / "val_summary.csv", index=False)
    print("\nvalidation results")
    print(summary.round(3).T.to_string(header=False))
    trained = summary.iloc[1:]
    print(f"\ntile PR-AUC over {len(trained)} seeds, mean ± standard deviation: "
          f"{trained['tile_pr_auc'].mean():.3f} ± {trained['tile_pr_auc'].std():.3f}")
    print(f"kept seed {best} in {keep}. The test split was not used.")


if __name__ == "__main__":
    main()
