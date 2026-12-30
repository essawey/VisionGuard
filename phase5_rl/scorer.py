"""Score one tile of a board (Task 07-A). The RL environment calls this when it reveals a tile.

From the repository folder:
    from phase5_rl.scorer import load_scorer, score_patch
    from phase5_rl.tiles import cut_tile, load_board
    model, config = load_scorer()
    board = load_board("photo.JPG")
    score = score_patch(model, cut_tile(board, 5))

Run the checks with: python -m phase5_rl.scorer
"""
import torch

from phase1_baseline.release import load_release
from phase5_rl.tiles import TILE_SIZE

SCORER = "phase5_rl/scorer"


def load_scorer(folder=SCORER, device="cpu"):
    """The model, ready to use, and its config. Stops if the weights were changed."""
    return load_release(folder, device)


@torch.inference_mode()
def score_patch(model, patch):
    """Probability, from 0 to 1, that this one tile shows a defect.

    It takes the tile and not the board, so nothing about hidden tiles can leak into the score.
    """
    if patch.shape != (3, TILE_SIZE, TILE_SIZE):
        raise ValueError(f"expected one tile of shape (3, {TILE_SIZE}, {TILE_SIZE}), got {tuple(patch.shape)}")
    device = next(model.parameters()).device
    return model(patch.unsqueeze(0).to(device)).item()


if __name__ == "__main__":
    model, config = load_scorer()
    patch = torch.rand(3, TILE_SIZE, TILE_SIZE)
    score = score_patch(model, patch)
    assert isinstance(score, float) and 0 <= score <= 1
    assert score_patch(model, patch) == score, "the same tile must always get the same score"
    try:
        score_patch(model, torch.rand(3, 504, 672))
    except ValueError:
        pass
    else:
        raise AssertionError("a whole board was accepted as a tile")
    print(f"seed {config['seed']}, threshold {config['threshold']:.3f}")
    print("ALL CHECKS PASSED")
