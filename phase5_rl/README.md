# Phase 5 (optional): reinforcement learning inspection policy

## Task 07-A: tile scorer

`score_patch(model, patch)` gives the probability that one tile of a board shows a defect.

```python
from phase5_rl.scorer import load_scorer, score_patch
from phase5_rl.tiles import cut_tile, load_board

model, config = load_scorer()
board = load_board("photo.JPG")
score = score_patch(model, cut_tile(board, 4))
```

| File | Contents |
|---|---|
| `tiles.py` | Cuts a photo into 9 tiles and labels each tile from the defect mask |
| `scorer.py` | `load_scorer()` and `score_patch()` |
| `train_scorer.py` | Adapts v1.0 to tiles, seeds 0 to 2, graded on validation |
| `tile_cost.py` | Measures the time per tile |
| `scorer/` | The chosen model, its settings, `val_summary.csv`, `val_tiles.csv` and `tile_cost.csv` |

### Design

- **Tiles.** The photo is resized to 672 x 504, three times as wide as the 224 x 224 picture that v1.0 sees, and cut into 3 rows of 3 tiles:

  ```
  0 1 2
  3 4 5
  6 7 8
  ```

  The rows overlap. The middle column holds all four pins and the middle row holds the whole height of the board. An earlier grid of 12 tiles cut through the pins, so good boards looked as if pins were missing.
- **Model.** It starts from `models/v1.0`. Only its last block and final layer are trained, on crops of the training boards. v1.0 itself is unchanged. Without this step v1.0 cannot judge tiles: see the first row of `val_summary.csv`.
- **No blacked-out photos.** The model only ever sees full crops, in training and in use.
- **Tile labels.** A tile counts as defective if it shows at least 60 defect pixels. Tiles with fewer are left out.
- **Pins up or down.** Most defective boards were photographed pins down and most good boards pins up. So a third of the training crops are clean parts of defective boards, and crops are flipped at random.
- **Threshold.** Chosen on validation, for a board whose score is the highest of its 9 tile scores, with one missed defect costing 10 false rejects.

### What the next tasks must take into account

1. **A fixed order is a strong rival.** In 78 of the 79 defective boards of the training and validation splits, tile 4 or tile 7 shows a defect. So the rule "look at 4, then 7" must be one of the baselines in 07-C.
2. **v1.0 on the whole photo costs as much computation as one tile**, because its input is also 224 x 224. A policy that opens several tiles is slower than v1.0. It has to earn that with fewer mistakes.
3. **Scores on training boards look too good**, because the scorer was trained on them (in a CPU trial, tile PR-AUC 0.93 on training boards against 0.84 on validation boards). A policy trained on those scores would trust the scorer too much. For 07-D, get the training boards' scores from scorers that did not see them (cross-fitting).
4. **The policy may only see the scores of tiles it has opened.**
5. **The test split has not been used here.** It is needed once, for the final comparison in 07-E.
