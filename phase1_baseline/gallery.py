"""Draw the gallery of mistakes and correct cases (Task 02-H).

Usage, from the repository folder:
    python -m phase1_baseline.gallery --data-root DATA

Only saved scores and saved masks are used. No model is loaded and nothing is chosen
or changed here. The text that goes with the pictures is in gallery/README.md.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFilter, ImageFont

SAVED = Path("phase1_baseline/localisation")
OUT = Path("phase1_baseline/gallery")
GREEN, RED = (0, 255, 0), (255, 0, 0)
PANEL, TITLE = 480, 44

# (split, board), in the order of the pages in README.md
PAGES = {
    "1_v1_missed_defects": [("test", "Anomaly/060"), ("val", "Anomaly/063"), ("val", "Anomaly/086")],
    "2_v1_rejected_good_boards": [("test", "Normal/0793"), ("test", "Normal/0676"), ("val", "Normal/0691")],
    "3_unet_missed_test": [("test", "Anomaly/001"), ("test", "Anomaly/047"), ("test", "Anomaly/078")],
    "4_unet_missed_val": [("val", "Anomaly/049"), ("val", "Anomaly/052"), ("val", "Anomaly/057")],
    "5_unet_marked_good_boards": [("test", "Normal/0003"), ("test", "Normal/0236"),
                                  ("test", "Normal/0068"), ("test", "Normal/0453")],
    "6_correct_cases": [("test", "Anomaly/011"), ("test", "Anomaly/015"), ("test", "Anomaly/054"),
                        ("test", "Anomaly/098"), ("test", "Normal/0655"), ("test", "Normal/0005")],
}


def outline(mask):
    """The pixels just outside a mask, so that the defect itself stays visible."""
    grown = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(9))
    return (np.asarray(grown) > 0) & ~mask


def close_up(area, width, height):
    """A square around the marked area, or around the middle of the board if nothing is marked."""
    if area.any():
        ys, xs = np.where(area)
        side = int(min(max(np.ptp(xs), np.ptp(ys)) + 160, height))
        middle_x, middle_y = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    else:
        side, middle_x, middle_y = 560, width // 2 - 30, height * 6 // 10
    left = int(np.clip(middle_x - side // 2, 0, width - side))
    top = int(np.clip(middle_y - side // 2, 0, height - side))
    return left, top, left + side, top + side


def draw_board(split, board, row, root, reject, font):
    kind, number = board.split("/")
    with Image.open(root / row["image"]) as im:
        photo = im.convert("RGB")
    width, height = photo.size
    labelled = marked = np.zeros((height, width), bool)
    if row["label"] == 1:
        with Image.open(root / f"pcb1/Data/Masks/Anomaly/{number}.png") as m:
            labelled = np.asarray(m) > 0
    mask_file = (SAVED / "test" if split == "test" else SAVED) / "masks" / f"{kind}_{number}.png"
    if mask_file.exists():  # a good board without a mark has no saved mask
        with Image.open(mask_file) as m:
            marked = np.asarray(m.resize((width, height), Image.NEAREST)) > 0

    pixels = np.array(photo)
    pixels[outline(labelled)] = GREEN
    pixels[outline(marked)] = RED
    drawn = Image.fromarray(pixels)
    box = close_up(labelled if labelled.any() else marked, width, height)
    whole = drawn.resize((PANEL * width // height, PANEL), Image.LANCZOS)
    panels = [whole] + [p.crop(box).resize((PANEL, PANEL), Image.LANCZOS) for p in (photo, drawn)]

    verdict = "reject" if row["v1_score"] >= reject else "pass"
    text = f"{split.upper()}  {board}  ({row['defect_type']})    v1.0 score {row['v1_score']:.3f}: {verdict}    "
    if row["label"] == 1:
        text += f"U-Net Dice {row['dice']:.2f}"
    else:
        text += f"U-Net marked {row['predicted_pixels']} pixels" if marked.any() else "U-Net: no mark"
    strip = Image.new("RGB", (sum(p.width for p in panels) + 20, PANEL + TITLE), "white")
    ImageDraw.Draw(strip).text((8, 8), text, fill="black", font=font)
    x = 0
    for panel in panels:
        strip.paste(panel, (x, TITLE))
        x += panel.width + 10
    return strip


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    root = Path(parser.parse_args().data_root)

    reject = json.loads(Path("models/v1.0/config.json").read_text())["threshold"]
    tables = {"val": pd.read_csv(SAVED / "val_boards.csv"),
              "test": pd.read_csv(SAVED / "test/test_boards.csv")}
    rows = {(split, "/".join(Path(row["image"]).with_suffix("").parts[-2:])): row
            for split, table in tables.items() for _, row in table.iterrows()}

    OUT.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=24)
    for page, boards in PAGES.items():
        strips = [draw_board(split, board, rows[split, board], root, reject, font)
                  for split, board in boards]
        picture = Image.new("RGB", (strips[0].width, sum(s.height for s in strips)), "white")
        y = 0
        for strip in strips:
            picture.paste(strip, (0, y))
            y += strip.height
        picture.save(OUT / f"{page}.jpg", quality=88)
        print(f"saved {OUT / page}.jpg")


if __name__ == "__main__":
    main()
