"""Cut a board photo into 9 high-resolution tiles (Task 07-A).

The photo is resized to 672 x 504 and cut into 3 rows of 3 tiles, 224 x 224 pixels each:
    0 1 2
    3 4 5
    6 7 8
The columns lie side by side. The rows overlap by 84 pixels. This way the middle column holds
all four pins and the middle row holds the whole height of the board. A cut through the pins
would make a good board look as if pins are missing.

A tile is a real crop. It is never a whole photo with parts blacked out, because the model has
not learned to read such pictures.
Run the checks with: python -m phase5_rl.tiles
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

TILE_SIZE = 224
HEIGHT, WIDTH = 504, 672  # nearly the shape of the photos (1070 x 1404)
# top left corner of every tile
CORNERS = [(top, left) for top in (0, 140, 280) for left in (0, 224, 448)]
TILES = len(CORNERS)
# A tile with this many defect pixels counts as defective. The smallest defect outside the test
# split has about 300. Tiles with fewer show only a sliver of a defect, so they are neither
# trained on nor graded.
CLEAR_DEFECT = 60


def load_board(path):
    """The photo as a tensor [3, 504, 672] of whole numbers from 0 to 255."""
    with Image.open(path) as im:
        im = im.convert("RGB").resize((WIDTH, HEIGHT), Image.BILINEAR)
    return torch.from_numpy(np.array(im)).permute(2, 0, 1)


def load_mask(path):
    """True where the photo has a defect, [504, 672]. A good board has no mask file."""
    if pd.isna(path):
        return torch.zeros(HEIGHT, WIDTH, dtype=torch.bool)
    with Image.open(path) as im:
        return torch.from_numpy(np.array(im.resize((WIDTH, HEIGHT), Image.NEAREST)) > 0)


def cut_patch(board, top, left):
    """A crop with pixels in [0, 1], as CONTRACT.md asks."""
    return board[:, top:top + TILE_SIZE, left:left + TILE_SIZE].float() / 255


def cut_tile(board, tile):
    """One tile of the board, [3, 224, 224]."""
    if not 0 <= tile < TILES:
        raise ValueError(f"tile must be from 0 to {TILES - 1}, got {tile}")
    return cut_patch(board, *CORNERS[tile])


def tile_labels(mask):
    """For each of the 9 tiles: 1 = defect, 0 = clean, -1 = only a sliver of a defect."""
    pixels = torch.stack([mask[top:top + TILE_SIZE, left:left + TILE_SIZE].sum() for top, left in CORNERS])
    return torch.where(pixels >= CLEAR_DEFECT, 1, torch.where(pixels == 0, 0, -1))


def load_split(csv_path, data_root, split):
    """The rows of one split, with all its boards and masks in memory."""
    table = pd.read_csv(csv_path)
    rows = table[table["split"] == split].reset_index(drop=True)
    root = Path(data_root)
    with ThreadPoolExecutor(4) as pool:
        boards = list(pool.map(lambda name: load_board(root / name), rows["image"]))
        masks = list(pool.map(lambda name: load_mask(name if pd.isna(name) else root / name), rows["mask"]))
    return rows, torch.stack(boards), torch.stack(masks)


if __name__ == "__main__":
    # a board whose pixels hold their own row and column number
    rows = (torch.arange(HEIGHT) // 4).view(-1, 1).expand(-1, WIDTH)
    columns = (torch.arange(WIDTH) // 4).expand(HEIGHT, -1)
    board = torch.stack([rows, columns, columns]).to(torch.uint8)
    for tile, (top, left) in enumerate(CORNERS):
        patch = cut_tile(board, tile)
        assert patch.shape == (3, TILE_SIZE, TILE_SIZE)
        assert patch[0, 0, 0] * 255 == top // 4 and patch[1, 0, 0] * 255 == left // 4
    assert CORNERS[-1] == (HEIGHT - TILE_SIZE, WIDTH - TILE_SIZE), "the tiles do not reach the edge"

    mask = torch.zeros(HEIGHT, WIDTH, dtype=torch.bool)
    mask[160:180, 216:228] = True  # rows 0 and 1; 160 pixels in column 0 and 80 in column 1
    mask[0, 671] = True            # a sliver in tile 2
    assert tile_labels(mask).tolist() == [1, 1, -1, 1, 1, 0, 0, 0, 0]
    print("ALL CHECKS PASSED")
