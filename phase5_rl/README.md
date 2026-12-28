# Phase 5 (optional): reinforcement learning inspection policy

| Task | What | Main file |
|---|---|---|
| 07-A | Tile scorer | `scorer.py` |
| 07-B | Inspection environment | `env.py` |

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

## Task 07-B: inspection environment

One episode is one board. The policy gets a cheap overview, opens tiles one by one and then decides. A tile that is not open stays hidden.

```python
from phase5_rl.env import InspectionEnv, load_boards

env = InspectionEnv(load_boards("train"), budget=3)
observation = env.reset(board=0, view=2)
while not env.done:
    action = policy(observation, env.valid())
    observation, reward, done, info = env.step(action)
```

| File | Contents |
|---|---|
| `env.py` | The environment. `python -m phase5_rl.env` checks it |
| `score_boards.py` | Scores all tiles once, so that an episode needs no GPU |
| `overview_check.py` | Measures how much the overview alone gives away |
| `boards/` | Scores of the training and validation boards, `summary.csv` and `overview_check.csv` |

### Design

| Part | Choice |
|---|---|
| Hidden | Whether the board is defective, its file name, its mask, and the score of every closed tile |
| Observation | Overview (pins up or down), opened tiles, their scores, the highest of these scores, tiles left in the budget |
| Actions | 0 to 8 open a tile, 9 PASS, 10 FAIL, 11 REFER to a person. `env.valid()` is the action mask |
| Budget | 3 tiles by default, any number from 1 to 9 |
| Fallback | When the last tile of the budget is opened, the episode ends: FAIL if an opened tile reaches the threshold of the scorer, otherwise PASS. `fallback="refer"` sends the board to a person instead |
| Detector | Frozen. All tiles are scored ahead of time, and a score is shown only after its tile is opened |

| Reward | Value |
|---|---|
| Open a tile | -1 |
| Correct PASS or FAIL | +10 |
| Defective board passed | -100 |
| Good board failed | -20 |
| REFER | -5 |

The rewards are the example values of the project brief, not measured costs. Change them with `Rewards(missed_defect=-50)`.

**Why 3 tiles.** On the Tesla T4, scoring all 9 tiles in one batch takes as long as 3.45 single tiles (`scorer/tile_cost.csv`). A policy that opens 4 or more tiles one by one is slower than simply scoring all of them.

**Highest score.** It is the evidence so far and follows the rule of Task 07-A. It is not a calibrated probability.

### Why the policy does not see the photo

The brief suggests a small photo as the overview. In pcb1 that photo gives the answer away. A small classifier that sees only a grey photo of 24 x 32 pixels, and no tile, reaches a validation AUROC of 0.97 (`boards/overview_check.csv`). Most defects cannot be seen at that size. The light, the shadows and the direction of the board differ between the photos of good and defective boards. A policy could then "find" defects without inspecting anything.

So the policy only sees whether the pins point up or down, which helps it to choose a tile. The direction is also linked to the label in the photos. Training with random views removes that link: over the 4 views every board is seen equally often in both directions, and the AUROC of the overview falls to 0.5. `overview="photo"` is still there for a saliency heuristic and for showing this effect.

The directions come from `phase1_baseline/gallery/pin_direction.csv`, which uses image matching and no labels. One board without pins (`Anomaly/049`) was read by eye.

### Where the scores come from

- **Validation boards** are scored by `scorer/`. View 0 uses the scores saved in Task 07-A, because the threshold is exactly the score of one defective board. On another computer a rounding difference can put that board on the wrong side.
- **Training boards** are scored by 5 other models. The training boards are split into 5 parts, and near-duplicates stay together. For each part, both training steps (whole boards as for v1.0, then tiles) are repeated without it. So each board is scored by a model that has not seen it. Starting from v1.0 itself would not be clean, because v1.0 was trained on all training boards. The validation split picks the best epoch, as it did for v1.0.
- `scorer/` and `models/v1.0` are not changed.

### Rules for 07-C to 07-E

1. **Train with a random view, report with view 0:** `env.reset(board, view=random.integers(4))` in training and `env.reset(board)` for results.
2. **Only `observe()` and `valid()` may reach a policy.** `info` holds the label after the end and is only for results.
3. **Train on `train`, choose settings on `val`.** One board belongs to one split only, in all 4 views. The scorer's threshold was chosen on `val`, so results on `val` are optimistic. Compare the unseen training boards with `val` in `boards/summary.csv`.
4. **Every policy uses this environment** with the same budget, so the comparison is fair. A fixed order runs through `step()` too.
5. **A referred board is not a missed defect, but it costs a person's time.** Report the referrals next to recall, or use `allow_refer=False`.
6. **Report time as well as tiles**, with `scorer/tile_cost.csv`. Opening the photo is part of the cost.
7. **The test split has not been used.** 07-E needs it once.
