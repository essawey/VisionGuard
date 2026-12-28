"""Find which way the pins point in every photo (used by the error gallery, Task 02-H).

Usage, from the repository folder:
    python -m phase1_baseline.pin_direction --data-root DATA

Each small grey photo is compared with three photos that have the pins up and three that
have them down, at every shift. The better match wins. No model is used.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

SPLIT_CSV = "splits/pcb1.csv"
OUT = Path("phase1_baseline/gallery/pin_direction.csv")
GOOD = "pcb1/Data/Images/Normal/{}.JPG"
EXAMPLES = {"up": ("0003", "0047", "0236"), "down": ("0676", "0793", "0691")}
# this board has lost all its pins, so its direction was read from the printed text
READ_BY_EYE = {"pcb1/Data/Images/Anomaly/049.JPG": "down"}


def small_grey(path):
    with Image.open(path) as im:
        pixels = np.asarray(im.convert("L").resize((175, 133)), dtype=float)
    pixels = pixels - pixels.mean()
    return pixels / np.linalg.norm(pixels)


def best_match(photos, example):
    """The highest similarity of each photo with the example over all shifts."""
    product = np.fft.rfft2(photos) * np.conj(np.fft.rfft2(example))
    return np.fft.irfft2(product, s=example.shape).max(axis=(1, 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    root = Path(parser.parse_args().data_root)

    table = pd.read_csv(SPLIT_CSV)[["image", "split", "label"]]
    photos = np.stack([small_grey(root / image) for image in table["image"]])
    place = {image: i for i, image in enumerate(table["image"])}
    match = {way: np.max([best_match(photos, photos[place[GOOD.format(n)]]) for n in names], axis=0)
             for way, names in EXAMPLES.items()}
    table["pins"] = np.where(match["up"] > match["down"], "up", "down")
    for image, way in READ_BY_EYE.items():
        table.loc[place[image], "pins"] = way

    OUT.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT, index=False)
    print(pd.crosstab(table["label"].map({0: "good", 1: "defective"}), table["pins"]))


if __name__ == "__main__":
    main()
