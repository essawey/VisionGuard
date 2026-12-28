"""Train the mask U-Net and grade it on validation (Task 02-G).

Usage, from the repository folder:
    python -m phase1_baseline.localise --data-root DATA --out OUT

It trains seeds 0, 1 and 2, then copies the seed with the best validation Dice, with
its masks and overlays, to phase1_baseline/localisation. The test split is not used.
"""
import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from sklearn.metrics import average_precision_score
from torch.nn import functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision.transforms.functional import to_pil_image

from data import IMAGE_SIZE, SEEDS, PCBDataset, get_loader, set_seed
from evaluate import mask_metrics, predict
from phase1_baseline.localise_model import SMALLEST_MARK, MaskUNet, to_masks
from phase1_baseline.release import file_hash, load_release
from phase1_baseline.train import SPLIT_CSV, cache_resized, git_commit

DETECTOR = "models/v1.0"
# the decoder starts from random weights and the encoder from good ones, so it gets smaller steps
DECODER_RATE, ENCODER_RATE = 1e-3, 1e-4
WEIGHT_DECAY, BATCH_SIZE = 1e-4, 16
IMAGES_PER_EPOCH = 192  # drawn at random, about half of them defective
PIXEL_WEIGHT = 5        # weight of the pixel loss next to the Dice loss
THRESHOLDS = np.round(np.arange(0.05, 0.96, 0.05), 2)
GREEN, RED = (0, 255, 0), (255, 0, 0)


def balanced_loader(data_root, seed):
    """Training batches in which about half the boards are defective."""
    dataset = PCBDataset(SPLIT_CSV, data_root, "train", augment=True)
    labels = dataset.rows["label"]
    weights = (1 / labels.map(labels.value_counts())).tolist()
    generator = torch.Generator().manual_seed(seed)
    sampler = WeightedRandomSampler(weights, IMAGES_PER_EPOCH, generator=generator)
    return DataLoader(dataset, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2,
                      pin_memory=torch.cuda.is_available(), generator=generator)


def mask_loss(logits, masks):
    """Pixel loss on every board, plus Dice loss on the defective boards.

    Dice is worked out for each board on its own. Otherwise the few very large
    defects would hide the typical one, which covers only about 100 pixels.
    """
    pixel = F.binary_cross_entropy_with_logits(logits, masks)
    probabilities = torch.sigmoid(logits)
    overlap = (probabilities * masks).sum(dim=(1, 2, 3))
    total = probabilities.sum(dim=(1, 2, 3)) + masks.sum(dim=(1, 2, 3))
    defective = masks.sum(dim=(1, 2, 3)) > 0
    if not defective.any():
        return PIXEL_WEIGHT * pixel
    dice = (2 * overlap + 1) / (total + 1)
    return PIXEL_WEIGHT * pixel + (1 - dice[defective]).mean()


@torch.no_grad()
def predict_masks(model, loader, device):
    """Predicted defect probabilities and true masks, for every board in the loader."""
    model.to(device).eval()
    pixels, masks = [], []
    for batch in loader:
        pixels.append(model(batch["image"].to(device))[:, 0].float().cpu())
        masks.append(batch["mask"][:, 0] > 0)
    return torch.cat(pixels).numpy(), torch.cat(masks).numpy()


@torch.no_grad()
def heatmap(detector, loader, device):
    """Class activation map of v1.0, stretched from 7 x 7. Approximate by nature."""
    detector.to(device).eval()
    # the backbone up to layer4, without its average pooling
    layers = torch.nn.Sequential(*list(detector.backbone.children())[:-2])
    maps = []
    for batch in loader:
        deepest = layers((batch["image"].to(device) - detector.mean) / detector.std)
        values = torch.einsum("nchw,c->nhw", deepest, detector.head.weight[0])
        maps.append(F.interpolate(values[:, None], size=IMAGE_SIZE, mode="bilinear")[:, 0].cpu())
    return torch.cat(maps).numpy()


def board_table(rows, scores, pixels, masks, threshold):
    """One row per board: Dice and IoU (defective boards only) and the size of the mark."""
    table = rows[["image", "label", "defect_type"]].reset_index(drop=True).copy()
    table["v1_score"] = scores
    predicted = to_masks(pixels, threshold)
    grades = [mask_metrics(p, m) if m.any() else {"dice": np.nan, "iou": np.nan}
              for p, m in zip(predicted, masks)]
    table["dice"] = [g["dice"] for g in grades]
    table["iou"] = [g["iou"] for g in grades]
    table["true_pixels"] = masks.sum(axis=(1, 2))
    table["predicted_pixels"] = predicted.sum(axis=(1, 2))
    table["shared_pixels"] = (predicted & masks).sum(axis=(1, 2))
    return table


def summarise(table, pixels, masks, reject):
    """Dice and IoU are the mean over defective boards. Pixel numbers pool all boards."""
    defective, good = table[table["label"] == 1], table[table["label"] == 0]
    shared = int(table["shared_pixels"].sum())
    return {
        "dice": float(defective["dice"].mean()),
        "iou": float(defective["iou"].mean()),
        "defects_touched": int((defective["shared_pixels"] > 0).sum()),
        "defective_boards": len(defective),
        "good_boards_marked": int((good["predicted_pixels"] > 0).sum()),
        # what a user would see if the mask is shown only on boards that v1.0 rejects
        "good_boards_marked_and_rejected": int(((good["predicted_pixels"] > 0) & (good["v1_score"] >= reject)).sum()),
        "good_boards": len(good),
        "pixel_precision": shared / max(1, int(table["predicted_pixels"].sum())),
        "pixel_recall": shared / int(table["true_pixels"].sum()),
        "pixel_pr_auc": float(average_precision_score(masks.ravel(), pixels.ravel())),
    }


def best_threshold(pixels, masks, choices):
    """Threshold with the highest mean Dice over the defective boards."""
    defective = masks.any(axis=(1, 2))
    pixels, masks = pixels[defective], masks[defective]

    def mean_dice(threshold):
        return np.mean([mask_metrics(p, m)["dice"] for p, m in zip(to_masks(pixels, threshold), masks)])

    return float(max(choices, key=mean_dice))


def outline(mask):
    """The pixels just outside a mask, so that the defect itself stays visible."""
    grown = F.max_pool2d(torch.from_numpy(mask).float()[None, None], 5, stride=1, padding=2)[0, 0]
    return (grown.numpy() > 0) & ~mask


def save_pictures(folder, dataset, table, pixels, masks, threshold, reject):
    """For every defective board, and every good board with a mark, save the mask and an overlay.

    Overlay: the board, the labelled defect (green) and the predicted defect (red).
    """
    folder = Path(folder)
    for name in ("masks", "overlays"):
        (folder / name).mkdir(parents=True, exist_ok=True)
    scale, predictions = 2, to_masks(pixels, threshold)
    for i, row in table.iterrows():
        predicted = predictions[i]
        if row["label"] == 0 and not predicted.any():
            continue
        name = f"{Path(row['image']).parent.name}_{Path(row['image']).stem}.png"
        Image.fromarray(predicted.astype(np.uint8) * 255).save(folder / "masks" / name)

        board = np.array(to_pil_image(dataset[i]["image"]))
        panels = [board, board.copy(), board.copy()]
        panels[1][outline(masks[i])] = GREEN
        panels[2][outline(predicted)] = RED
        strip = Image.fromarray(np.concatenate(panels, axis=1))
        strip = strip.resize((strip.width * scale, strip.height * scale), Image.NEAREST)
        picture = Image.new("RGB", (strip.width, strip.height + 40), "white")
        picture.paste(strip, (0, 40))
        verdict = "reject" if row['v1_score'] >= reject else "pass"
        dice = "good board, should be empty" if row["label"] == 0 else f"Dice {row['dice']:.2f}"
        draw, width = ImageDraw.Draw(picture), IMAGE_SIZE * scale
        for column, text in enumerate((
                f"{name[:-4]} ({row['defect_type']})\nv1.0 score {row['v1_score']:.3f}: {verdict}",
                "green: labelled defect", f"red: predicted defect\n{dice}")):
            draw.text((column * width + 6, 5), text, fill="black")
        picture.save(folder / "overlays" / name.replace(".png", ".jpg"), quality=90)


def train_seed(seed, cache, out, epochs, device):
    """Train one U-Net. The last epoch is kept, so validation only sets the threshold."""
    set_seed(seed)
    torch.backends.cudnn.deterministic = True
    loader = balanced_loader(cache, seed)
    model = MaskUNet().to(device)
    optimiser = torch.optim.AdamW([{"params": model.encoder.parameters(), "lr": ENCODER_RATE},
                                   {"params": model.decoder.parameters(), "lr": DECODER_RATE}],
                                  weight_decay=WEIGHT_DECAY)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs * len(loader))
    history, start = [], time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in loader:
            loss = mask_loss(model.logits(batch["image"].to(device)), batch["mask"].to(device))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            schedule.step()
            total += loss.item() / len(loader)
        history.append({"epoch": epoch, "train_loss": total})
        if epoch % 10 == 0 or epoch == epochs:
            print(f"seed {seed}  epoch {epoch}/{epochs}  loss {total:.3f}", flush=True)
    pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    torch.save(model.state_dict(), out / "model.pt")
    return model, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--cache-root", help="default: DATA_ROOT with the image size added")
    parser.add_argument("--out", required=True, help="folder for all three seeds")
    parser.add_argument("--keep", default="phase1_baseline/localisation", help="folder for the chosen seed")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    args = parser.parse_args()
    keep = Path(args.keep)
    if keep.exists():
        raise SystemExit(f"{keep} already exists, so nothing was trained or changed.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    hardware = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    print(f"training on {hardware}")
    cache = args.cache_root or f"{str(args.data_root).rstrip('/')}_{IMAGE_SIZE}"
    cache_resized(SPLIT_CSV, args.data_root, cache)
    val_loader = get_loader("val", SPLIT_CSV, cache)
    rows = val_loader.dataset.rows
    detector, detector_config = load_release(DETECTOR)
    reject = detector_config["threshold"]
    _, scores = predict(detector, val_loader, device)

    results = []
    for seed in args.seeds:
        out = Path(args.out) / f"seed{seed}"
        out.mkdir(parents=True, exist_ok=True)
        model, seconds = train_seed(seed, cache, out, args.epochs, device)
        pixels, masks = predict_masks(model, val_loader, device)
        threshold = best_threshold(pixels, masks, THRESHOLDS)
        table = board_table(rows, scores, pixels, masks, threshold)
        table.to_csv(out / "val_boards.csv", index=False)
        save_pictures(out, val_loader.dataset, table, pixels, masks, threshold, reject)
        result = {"method": "U-Net", "seed": seed, "split": "val", "mask_threshold": threshold,
                  **summarise(table, pixels, masks, reject)}
        results.append(result)
        (out / "config.json").write_text(json.dumps({
            "task": "02-G localisation", "model": "MaskUNet",
            "model_sha256": file_hash(out / "model.pt"), "seed": seed,
            "image_size": IMAGE_SIZE, "mask_threshold": threshold,
            "smallest_mark": SMALLEST_MARK,
            "threshold_rule": "highest mean Dice over the defective validation boards",
            "training": {"epochs": args.epochs, "images_per_epoch": IMAGES_PER_EPOCH,
                         "batch_size": BATCH_SIZE, "encoder_lr": ENCODER_RATE,
                         "decoder_lr": DECODER_RATE, "weight_decay": WEIGHT_DECAY,
                         "pixel_weight": PIXEL_WEIGHT, "seconds": seconds},
            "parameters": sum(p.numel() for p in model.parameters()),
            "hardware": hardware, "torch": torch.__version__, "commit": git_commit(),
            "validation": result}, indent=2) + "\n")
        print(f"seed {seed}: Dice {result['dice']:.3f}, IoU {result['iou']:.3f}, "
              f"{result['defects_touched']} of {result['defective_boards']} defects touched, "
              f"{result['good_boards_marked']} of {result['good_boards']} good boards marked", flush=True)

    # the heatmap needs no training, so it shows what the U-Net adds
    values = heatmap(detector, val_loader, device)
    choices = np.quantile(values[masks.any(axis=(1, 2))], np.linspace(0.5, 0.999, 60))
    threshold = best_threshold(values, masks, choices)
    table = board_table(rows, scores, values, masks, threshold)
    results.append({"method": "v1.0 heatmap (approximate)", "seed": 0, "split": "val",
                    "mask_threshold": threshold, **summarise(table, values, masks, reject)})

    summary = pd.DataFrame(results)
    best = max(results[:-1], key=lambda r: r["dice"])["seed"]
    shutil.copytree(Path(args.out) / f"seed{best}", keep)
    summary.to_csv(keep / "val_summary.csv", index=False)
    print("\nvalidation results")
    print(summary.drop(columns=["split"]).round(3).to_string(index=False))
    trained = summary.iloc[:-1]
    print(f"\nU-Net over {len(trained)} seeds, mean ± standard deviation: "
          f"Dice {trained['dice'].mean():.3f} ± {trained['dice'].std():.3f}, "
          f"IoU {trained['iou'].mean():.3f} ± {trained['iou'].std():.3f}")
    print(f"kept seed {best} in {keep}. The test split was not used.")


if __name__ == "__main__":
    main()
