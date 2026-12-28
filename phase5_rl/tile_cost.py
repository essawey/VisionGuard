"""Measure what it costs to look at one tile (Task 07-A).

Usage, from the repository folder, after train_scorer.py:
    python -m phase5_rl.tile_cost --data-root DATA

It times real validation photos on the CPU and, if there is one, the GPU, and writes
phase5_rl/scorer/tile_cost.csv. Every time is the median of many runs.
"""
import argparse
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision.transforms import functional as F

from data import IMAGE_SIZE
from phase1_baseline.release import load_release
from phase1_baseline.train import SPLIT_CSV
from phase5_rl.scorer import SCORER, load_scorer, score_patch
from phase5_rl.tiles import TILES, cut_tile, load_board

WARMUP = 10  # the first runs are slower than normal


def median_ms(step, runs):
    """Median time of step(0), step(1), ... in milliseconds.

    Every timed step ends with the score as a Python number, so the GPU has finished by then.
    """
    times = []
    for i in range(WARMUP + runs):
        start = time.perf_counter()
        step(i)
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times[WARMUP:]))


def giga_operations(model):
    """Multiply-add operations for one 224 x 224 input, in billions. The same on every computer."""
    total = 0

    def count(layer, inputs, output):
        nonlocal total
        per_output = layer.weight[0].numel()
        total += per_output * output.numel()

    hooks = [layer.register_forward_hook(count) for layer in model.modules()
             if isinstance(layer, (torch.nn.Conv2d, torch.nn.Linear))]
    score_patch(model, torch.zeros(3, IMAGE_SIZE, IMAGE_SIZE))
    for hook in hooks:
        hook.remove()
    return total / 1e9


def load_whole(path):
    """The whole board as v1.0 sees it, resized as in data.py."""
    with Image.open(path) as im:
        return F.to_tensor(F.resize(im.convert("RGB"), [IMAGE_SIZE, IMAGE_SIZE]))


@torch.inference_mode()
def score_all_at_once(model, board, device):
    """All 9 tiles in one batch. A policy that picks tiles one by one cannot do this."""
    return model(torch.stack([cut_tile(board, t) for t in range(TILES)]).to(device)).max().item()


def measure(device, paths, runs):
    scorer, _ = load_scorer(device=device)
    v1, _ = load_release("models/v1.0", device)
    boards, wholes = [load_board(p) for p in paths], [load_whole(p) for p in paths]
    n = len(paths)
    one_tile = median_ms(lambda i: score_patch(scorer, cut_tile(boards[i % n], i % TILES)), runs)
    return {
        "one tile: cut and score": one_tile,
        "9 tiles, one after another": median_ms(
            lambda i: [score_patch(scorer, cut_tile(boards[i % n], t)) for t in range(TILES)], runs // 5),
        "9 tiles in one batch": median_ms(lambda i: score_all_at_once(scorer, boards[i % n], device), runs // 5),
        # v1.0 takes a 224 x 224 picture too, so score_patch also times the whole small photo
        "v1.0 on the whole photo at 224 x 224": median_ms(lambda i: score_patch(v1, wholes[i % n]), runs),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--runs", type=int, default=100)
    args = parser.parse_args()

    table = pd.read_csv(SPLIT_CSV)
    names = table[table["split"] == "val"]["image"].iloc[::20]  # a few photos from the whole split
    paths = [Path(args.data_root) / name for name in names]
    # paid once per board, before any tile can be cut, and always on the CPU
    opening = {"open the photo for tiles (672 x 504)": median_ms(lambda i: load_board(paths[i % len(paths)]), 50),
               "open the photo for v1.0 (224 x 224)": median_ms(lambda i: load_whole(paths[i % len(paths)]), 50)}

    rows = []
    for device in ["cpu"] + (["cuda"] if torch.cuda.is_available() else []):
        name = (torch.cuda.get_device_name() if device == "cuda"
                else f"CPU {platform.machine()}, {torch.get_num_threads()} threads")
        times = {**(opening if device == "cpu" else {}), **measure(device, paths, args.runs)}
        rows += [{"hardware": name, "step": step, "median_ms": ms,
                  "times_one_tile": ms / times["one tile: cut and score"]} for step, ms in times.items()]
    result = pd.DataFrame(rows)
    result.to_csv(Path(SCORER) / "tile_cost.csv", index=False)
    print(result.round(2).to_string(index=False))
    scorer, _ = load_scorer()
    print(f"\n{giga_operations(scorer):.2f} billion multiply-adds per tile. v1.0 on the whole photo needs the "
          "same, because its input is just as large.")
    print(f"saved {Path(SCORER) / 'tile_cost.csv'}")


if __name__ == "__main__":
    main()
