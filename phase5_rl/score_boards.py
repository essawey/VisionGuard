"""Score every tile of the training and validation boards ahead of time (Task 07-B).

Usage, from the repository folder, after train_scorer.py:
    python -m phase5_rl.score_boards --data-root DATA --out OUT

The environment reads these scores when a tile is opened, so an episode needs no GPU.

Validation boards are scored by phase5_rl/scorer. Training boards are not, because that model
was trained on them and its scores would look too good. They are split into 5 parts. For each
part, both training steps (whole boards as for v1.0, then tiles) are repeated without it, and
the new model scores that part. So no board is scored by a model that has seen it.

models/v1.0 and phase5_rl/scorer are not changed. The test split is not used.
"""
import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from data import IMAGE_SIZE, get_loader, set_seed
from evaluate import detection_metrics, predict
from phase1_baseline.models import build_model
from phase1_baseline.release import load_release, save_release
from phase1_baseline.train import LEARNING_RATE, SPLIT_CSV, cache_resized, train_one_epoch
from phase5_rl.env import BOARDS, THUMBNAIL, VIEWS
from phase5_rl.scorer import SCORER, load_scorer
from phase5_rl.tiles import HEIGHT, TILES, WIDTH, load_split, tile_labels
from phase5_rl.train_scorer import PatchSampler, score_all_tiles, train_seed

FOLDS = 5
PINS = "phase1_baseline/gallery/pin_direction.csv"


def turn_boards(boards, view):
    """The boards in one of the 4 views of env.py."""
    sides = [side for bit, side in ((1, 3), (2, 2)) if view & bit]
    return boards.flip(sides) if sides else boards


def score_views(model, boards, device):
    """Score of every tile in every view, [boards, 4, 9]."""
    return np.stack([score_all_tiles(model, turn_boards(boards, view), device) for view in range(VIEWS)], axis=1)


def make_thumbnails(boards):
    """Small grey photos, [boards, 24, 32]. Each pixel is the average of a 21 x 21 square."""
    rows, columns = THUMBNAIL
    grey = boards.float().mean(dim=1)
    squares = grey.view(len(boards), rows, HEIGHT // rows, columns, WIDTH // columns)
    return squares.mean(dim=(2, 4)).round().to(torch.uint8).numpy()


def train_whole_boards(csv_path, cache, folder, settings, device):
    """Repeat the training of v1.0 on the training boards of csv_path. The settings are v1.0's own."""
    set_seed(settings["seed"])
    torch.backends.cudnn.deterministic = True
    train_loader = get_loader("train", csv_path, cache, seed=settings["seed"])
    val_loader = get_loader("val", csv_path, cache)
    model = build_model(settings["arm"]).to(device)
    epochs = settings["training"]["epochs"]
    counts = train_loader.dataset.rows["label"].value_counts()
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(counts[0] / counts[1], device=device))
    optimiser = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=LEARNING_RATE[settings["arm"]],
                                  weight_decay=settings["training"]["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs)
    best, weights = -1.0, Path(folder) / "best.pt"
    for _ in range(epochs):
        train_one_epoch(model, train_loader, loss_fn, optimiser, device)
        schedule.step()
        labels, scores = predict(model, val_loader, device)
        pr_auc = average_precision_score(labels, scores)
        if pr_auc > best:
            best = pr_auc
            torch.save(model.state_dict(), weights)
    save_release(Path(folder) / "start", weights, settings, {"val_pr_auc": float(best)})
    return Path(folder) / "start", best


def score_unseen(fold, held_out, rows, boards, masks, cache, epochs, seed, device):
    """Train without the held-out boards, then score only those."""
    _, v1_config = load_release("models/v1.0")
    table = pd.read_csv(SPLIT_CSV)
    with tempfile.TemporaryDirectory() as folder:
        csv_path = Path(folder) / "split.csv"
        table[~table["image"].isin(rows["image"][held_out])].to_csv(csv_path, index=False)
        start, best = train_whole_boards(csv_path, cache, folder, v1_config, device)
        print(f"part {fold + 1}/{FOLDS}: trained on whole boards, validation PR-AUC {best:.3f}", flush=True)
        kept = np.setdiff1d(np.arange(len(rows)), held_out)
        model, _ = train_seed(seed, PatchSampler(boards[kept], masks[kept], seed), epochs, device, start)
    return score_views(model, boards[held_out], device)


def use_saved_scores(rows, scores):
    """Put the validation scores of Task 07-A in view 0, so its results stay exactly the same.

    The threshold is the score of one board. A rounding difference between two computers could
    put that board on the other side of it.
    """
    saved = pd.read_csv(Path(SCORER) / "val_tiles.csv")
    assert (saved["image"].to_numpy().reshape(-1, TILES)[:, 0] == rows["image"]).all(), "the boards differ"
    saved = saved["score"].to_numpy(dtype=np.float32).reshape(-1, TILES)
    difference = np.abs(saved - scores[:, 0]).max()
    assert difference < 0.01, f"the scores differ from Task 07-A by up to {difference:.3f}"
    scores[:, 0] = saved
    return scores


def grade(name, view, scores, labels, defective, threshold):
    """Results if all 9 tiles are opened and the highest score counts."""
    clear = labels >= 0
    metrics = detection_metrics(defective, scores.max(axis=1), threshold)
    return {"boards": name, "view": view,
            "tile_pr_auc": average_precision_score(labels[clear], scores[clear]),
            "board_pr_auc": metrics["pr_auc"],
            "defects_found": metrics["tp"], "defective_boards": metrics["tp"] + metrics["fn"],
            "good_boards_rejected": metrics["fp"], "good_boards": metrics["fp"] + metrics["tn"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--cache-root", help="default: DATA_ROOT with the image size added")
    parser.add_argument("--out", required=True, help="finished parts are kept here, so a rerun continues")
    parser.add_argument("--keep", default=BOARDS, help="folder for the files the environment reads")
    parser.add_argument("--parts", type=int, nargs="+", default=list(range(1, FOLDS + 1)),
                        help="train only these parts, for example to share the work")
    args = parser.parse_args()
    out, keep = Path(args.out), Path(args.keep)
    if keep.exists():
        raise SystemExit(f"{keep} already exists, so nothing was trained or changed.")
    out.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"running on {torch.cuda.get_device_name() if device == 'cuda' else 'CPU'}\nloading the boards ...",
          flush=True)
    scorer, config = load_scorer(device=device)
    cache = args.cache_root or f"{str(args.data_root).rstrip('/')}_{IMAGE_SIZE}"
    cache_resized(SPLIT_CSV, args.data_root, cache)
    rows, boards, masks = load_split(SPLIT_CSV, args.data_root, "train")

    # boards of one group are nearly the same photo, so a group is never divided
    folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=0)
    parts = [held_out for _, held_out in folds.split(rows, rows["label"], rows["group"])]
    for fold, held_out in enumerate(parts):
        file = out / f"part{fold + 1}.npy"
        if fold + 1 not in args.parts or file.exists():
            continue
        scores = score_unseen(fold, held_out, rows, boards, masks, cache,
                              config["training"]["epochs"], config["seed"], device)
        np.save(file, scores)
        print(f"part {fold + 1}/{FOLDS}: scored {len(held_out)} boards it has not seen", flush=True)
    files = [out / f"part{fold + 1}.npy" for fold in range(FOLDS)]
    if not all(file.exists() for file in files):
        print("Some parts are still missing. Run this again without --parts when all are finished.")
        return

    unseen = np.full((len(rows), VIEWS, TILES), np.nan, dtype=np.float32)
    for held_out, file in zip(parts, files):
        unseen[held_out] = np.load(file)
    assert not np.isnan(unseen).any(), "a training board has no scores"
    val_rows, val_boards, val_masks = load_split(SPLIT_CSV, args.data_root, "val")
    val_scores = use_saved_scores(val_rows, score_views(scorer, val_boards, device))

    pins = pd.read_csv(PINS).set_index("image")["pins"]
    keep.mkdir(parents=True)
    results = []
    for split, table, photos, defects, scores in (
            ("train", rows, boards, masks, unseen),
            ("val", val_rows, val_boards, val_masks, val_scores)):
        labels = torch.stack([tile_labels(mask) for mask in defects]).numpy()
        defective = table["label"].to_numpy()
        np.savez_compressed(
            keep / f"{split}.npz", images=table["image"].to_numpy(dtype=str), labels=defective,
            tile_labels=labels, thumbnails=make_thumbnails(photos),
            pins_down=(pins[table["image"]] == "down").to_numpy(), scores=scores.astype(np.float32),
            threshold=config["threshold"])
        if split == "train":  # what the DQN would have been given without the 5 parts
            seen = score_all_tiles(scorer, photos, device)
            results.append(grade("train, model has seen them", 0, seen, labels, defective, config["threshold"]))
        for view in range(VIEWS):
            view_labels = turn_boards(torch.from_numpy(labels).view(-1, 1, 3, 3), view).reshape(-1, 9).numpy()
            results.append(grade(f"{split}, model has not seen them", view, scores[:, view],
                                 view_labels, defective, config["threshold"]))

    summary = pd.DataFrame(results)
    summary.to_csv(keep / "summary.csv", index=False)
    print(f"\nall 9 tiles opened, threshold {config['threshold']:.3f}\n"
          "view 0 = as photographed, 1 = mirrored left-right, 2 = mirrored top-bottom, 3 = both")
    print(summary.round(3).to_string(index=False))
    print(f"saved in {keep}. The test split was not used.")


if __name__ == "__main__":
    main()
