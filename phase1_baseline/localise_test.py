"""Grade the kept mask U-Net on the test split, once (Task 02-G).

Usage, from the repository folder:
    python -m phase1_baseline.localise_test --data-root DATA --check
    python -m phase1_baseline.localise_test --data-root DATA

With --check, only validation images are used. It confirms that the saved model still
gives the masks from its training run. Without --check, the same check runs first and
then the test split is used. Nothing is chosen here: the mask threshold comes from
validation. The classification test of v1.0 is not repeated.
"""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from data import get_loader
from evaluate import predict
from phase1_baseline.localise import DETECTOR, board_table, predict_masks, save_pictures, summarise
from phase1_baseline.localise_model import MaskUNet
from phase1_baseline.release import file_hash, load_release
from phase1_baseline.train import SPLIT_CSV

TOLERANCE = 0.01  # allowed difference in Dice between two computers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--folder", default="phase1_baseline/localisation")
    parser.add_argument("--check", action="store_true", help="validation only, test is not used")
    args = parser.parse_args()
    folder = Path(args.folder)
    results = folder / "test"
    if results.exists() and not args.check:
        raise SystemExit(f"{results} already exists. The test is run only once.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = json.loads((folder / "config.json").read_text())
    if file_hash(folder / "model.pt") != config["model_sha256"]:
        raise SystemExit(f"{folder / 'model.pt'} is not the file from the training run")
    model = MaskUNet(pretrained=False)
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    detector, detector_config = load_release(DETECTOR)
    threshold, reject = config["mask_threshold"], detector_config["threshold"]

    def grade(split):
        loader = get_loader(split, SPLIT_CSV, args.data_root)
        _, scores = predict(detector, loader, device)
        pixels, masks = predict_masks(model, loader, device)
        table = board_table(loader.dataset.rows, scores, pixels, masks, threshold)
        return loader.dataset, table, pixels, masks

    _, table, _, _ = grade("val")
    saved = pd.read_csv(folder / "val_boards.csv")
    difference = float((table["dice"] - saved["dice"]).abs().max())
    if table["image"].tolist() != saved["image"].tolist() or not difference <= TOLERANCE:
        raise SystemExit(f"validation Dice differs by up to {difference:.4f}, so stop here")
    print(f"same validation masks (largest Dice difference {difference:.1e})")
    if args.check:
        print("ALL CHECKS PASSED. The test split was not used.")
        return

    dataset, table, pixels, masks = grade("test")
    numbers = summarise(table, pixels, masks, reject)
    # saved before anything is printed, so a crash cannot lead to a second look at test
    results.mkdir()
    table.to_csv(results / "test_boards.csv", index=False)
    (results / "metrics.json").write_text(json.dumps(
        {"split": "test", "seed": config["seed"], "mask_threshold": threshold, **numbers}, indent=2) + "\n")
    save_pictures(results, dataset, table, pixels, masks, threshold, reject)
    for name, value in numbers.items():
        print(f"{name}: {value:.3f}" if isinstance(value, float) else f"{name}: {value}")
    print(f"saved {results}")


if __name__ == "__main__":
    main()
