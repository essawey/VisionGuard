# Phase 5 (optional): reinforcement learning inspection policy

| Task | What | Main file |
|---|---|---|
| 07-A | Tile scorer | `scorer.py` |
| 07-B | Inspection environment | `env.py` |
| 07-C | Rules without reinforcement learning | `baselines.py` |
| 07-D | Deep Q-Network | `dqn.py` |
| 07-E | Final comparison and decision | `RL_REPORT.md` |

**Result: reinforcement learning is dropped.** See [RL_REPORT.md](RL_REPORT.md). The sections below describe each task as it was finished, so they say that the test split was not used. It was used once, in 07-E.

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

## Task 07-C: rules without reinforcement learning

The trained policy of 07-D has to beat these rules. Run them from the repository folder, without a GPU and without photos (about 1 minute):

```
python -m phase5_rl.baselines
```

| File | Contents |
|---|---|
| `baselines.py` | The rules. `play()` can also grade a trained policy |
| `baselines/baseline_table.csv` | The results below, with times for the T4 and the CPU |
| `baselines/tile_budget.csv` | Results of four orders for budgets of 1 to 9 tiles |
| `baselines/v1_val_scores.csv` | Validation scores of v1.0, saved when it was trained |

Every tile rule stops with FAIL as soon as a tile reaches the scorer's threshold, and otherwise ends with PASS. All rules play through `env.step()` in view 0 with a budget of 3 tiles.

| Rule | How it chooses |
|---|---|
| v1.0 on the whole photo | Opens no tile. One look at the whole board |
| All 9 tiles in one batch | Nothing to choose |
| Random order | Mean of 100 random orders |
| Tiles 0, 1, 2 | Reading order |
| Most salient 3 tiles | Spectral residual saliency (Hou and Zhang, 2007) on the small grey photo. The photo only chooses tiles, it never decides |
| Tile 4, then 7 | Centre, then below it. The masks of the training boards alone also give this pair |
| Tile 4, then the pin side | Tile 7 if the pins point down, tile 1 if they point up |
| Tile 4, then 7, refer if unsure | As above, but a board that comes close to the threshold goes to a person. The cutoff has the highest reward on the training boards |
| Tiles 7, 4, 3 | Each next tile shows a defect on the most training boards not yet covered |

### Results

Times are per board on the Tesla T4, from `scorer/tile_cost.csv`. The photo is opened on the CPU. The reward counts the scoring time of v1.0 as 0.82 tiles and of the batch as 3.45 tiles.

**Training boards, scored by models that have not seen them.** This is the more realistic view. The refer cutoff and the order 7, 4, 3 were chosen on these boards, so those two rows look a little too good. v1.0 is missing here because it was trained on these boards.

| Rule | Defects found (of 59) | Missed | Referred | Good rejected (of 602) | Good referred | Tiles opened | Scoring, ms | With opening the photo, ms | Mean reward |
|---|---|---|---|---|---|---|---|---|---|
| All 9 tiles in one batch | 54 | 5 | 0 | 7 | 0 | - | 13.9 | 39.7 | 5.40 |
| Random order | 25.9 | 33.1 | 0 | 2.5 | 0 | 2.95 | 11.9 | 37.7 | 1.43 |
| Tiles 0, 1, 2 | 8 | 51 | 0 | 1 | 0 | 2.98 | 12.0 | 37.8 | -1.51 |
| Most salient 3 tiles | 35 | 24 | 0 | 3 | 0 | 2.89 | 11.6 | 37.5 | 2.98 |
| Tile 4, then 7 | 53 | 6 | 0 | 6 | 0 | 1.94 | 7.8 | 33.7 | 6.79 |
| Tile 4, then the pin side | 54 | 5 | 0 | 7 | 0 | 1.94 | 7.8 | 33.7 | 6.91 |
| Tile 4, then 7, refer if unsure | 53 | 3 | 3 | 6 | 10 | 1.94 | 7.8 | 33.7 | 6.99 |
| Tiles 7, 4, 3, from training masks | 53 | 6 | 0 | 6 | 0 | 2.85 | 11.5 | 37.3 | 5.87 |

**Validation boards.** Both thresholds were chosen on these boards, so every row looks too good.

| Rule | Defects found (of 20) | Missed | Referred | Good rejected (of 201) | Good referred | Tiles opened | Scoring, ms | With opening the photo, ms | Mean reward |
|---|---|---|---|---|---|---|---|---|---|
| v1.0 on the whole photo | 18 | 2 | 0 | 1 | 0 | - | 3.3 | 25.3 | 8.05 |
| All 9 tiles in one batch | 20 | 0 | 0 | 2 | 0 | - | 13.9 | 39.7 | 6.28 |
| Random order | 9.5 | 10.5 | 0 | 0.5 | 0 | 2.95 | 11.9 | 37.7 | 1.75 |
| Tiles 0, 1, 2 | 4 | 16 | 0 | 0 | 0 | 2.98 | 12.0 | 37.8 | -0.94 |
| Most salient 3 tiles | 13 | 7 | 0 | 1 | 0 | 2.88 | 11.6 | 37.4 | 3.50 |
| Tile 4, then 7 | 20 | 0 | 0 | 2 | 0 | 1.94 | 7.8 | 33.6 | 7.79 |
| Tile 4, then the pin side | 20 | 0 | 0 | 2 | 0 | 1.94 | 7.8 | 33.6 | 7.79 |
| Tile 4, then 7, refer if unsure | 20 | 0 | 0 | 2 | 5 | 1.94 | 7.8 | 33.6 | 7.45 |
| Tiles 7, 4, 3, from training masks | 20 | 0 | 0 | 2 | 0 | 2.83 | 11.4 | 37.2 | 6.90 |

### What they show

- **Two tiles do the work of nine.** "Tile 4, then 7" finds 53 of 59 defects on the unseen training boards, and all 9 tiles find 54. It opens 1.94 tiles on average.
- **The order matters.** With up to 3 tiles, a random order finds about 26 of 59.
- **Saliency is a weak guide.** It finds 35 of 59, more than a random order but far fewer than "tile 4, then 7". It opens tile 4 first on most boards, because the parts in the centre stand out, and seldom reaches tile 7.
- **v1.0 is the fastest and has the highest reward on `val`** (8.05 against 7.79). One look costs 3.3 ms, two tiles 7.8 ms. It misses 2 defects that the two tiles find, but 20 boards are too few to be sure.
- **Referral costs time.** The refer rule saves 3 of the 6 missed defects on the training boards and sends 10 good boards to a person. On `val` it sends 5 good boards and gains nothing.

### What 07-D and 07-E must take into account

1. **The rules to beat are "tile 4, then the pin side" and "tile 4, then 7".** Beating a random order means little.
2. **There is almost nothing left to gain in detection.** "Tile 4, then the pin side" already finds 54 of 59 and rejects 7 good boards, the same as opening all 9 tiles. More tiles cannot help, because the other missed defects are below the threshold in all 9 tiles. Only a referral or another threshold can.
3. **Referral must be compared with referral.** A policy that may refer gets a higher reward for that alone. Compare it with the refer rule, or use `allow_refer=False`.
4. **"Tile 4, then 7" depends on how the photos were taken.** 58 of the 59 defective training boards have the pins down. Mirrored top-bottom (view 2), it finds 35 of 59, and tiles 4 and 1 find 49.
5. **Equal recall.** On `val`, v1.0 can also find 20 of 20 with a lower threshold, but then it rejects 21 of 201 good boards. "Tile 4, then 7" rejects 2. Both thresholds were chosen on `val`, so 07-E has to repeat this comparison on the test split.

## Task 07-D: Deep Q-Network

`dqn.py` trains a small neural network that chooses the next action: open a tile, PASS, FAIL or REFER. It needs no GPU and no photos. Run it from the repository folder:

```
python -m phase5_rl.dqn check      # small checks with a known best answer, about 2 minutes
python -m phase5_rl.dqn tables     # the results below from the saved agents, a few seconds
python -m phase5_rl.dqn train      # train all 60 agents again, 30 to 40 minutes on 4 cores
```

`train` stops if `phase5_rl/dqn` exists. Use `--out another_folder` to repeat it.

| File | Contents |
|---|---|
| `dqn.py` | Training, grading and `load_agent()` |
| `dqn/agents/` | 10 agents trained on all training boards: with and without REFER, seeds 0 to 4 |
| `dqn/episodes.csv` | What every policy did on every board |
| `dqn/results.csv` | One row per policy and seed, with times for the T4 and the CPU |
| `dqn/differences.csv` | DQN minus rule, with 95% intervals |
| `dqn/rule_cutoffs.json` | The cutoffs of the tuned rules, fitted on all training boards |
| `dqn/config.json` | Settings and rewards |

### Design

| Part | Choice |
|---|---|
| Network | The 22 numbers of `flatten()`, two layers of 64, one output per action: the total reward still to come |
| Action mask | An action that `env.valid()` forbids gets the value minus infinity, both when acting and in the learning target |
| Replay buffer | The last 50,000 steps. Every update learns from 128 random ones |
| Target network | Follows the trained network slowly (0.5% per update), with the Double DQN target. It is also the final policy, because it is steadier |
| Loss | Squared error. The Huber loss, common for DQNs, would play down the rare reward of -100 |
| Weight decay | 0.3. Without it the network learned single made-up boards by heart |
| Training | 40,000 episodes, about 60 for each board, in random views. The last weights are kept |

**Where the settings come from.** They were chosen on made-up boards with a known best answer (the ones in `check`), before any DQN result on real boards was seen. There the agent earns 8.76 of 9.00.

**Split by source image.** The training boards are split into the 5 parts of `score_boards.py`. All 4 views of a board, and near-duplicates, stay in one part. Each part is graded by agents trained on the other 4. So all 59 defective training boards give a result from agents that have not seen them. The agents for `val` are trained on all training boards.

**No seed is chosen.** All results are means over 5 seeds.

**Tuned rules.** The DQN learns its own cutoffs from the rewards, and it may pass a board after one tile. The rules of 07-C can do neither. For a fair comparison there are two more rules. They open tile 4, then the tile at the pins, and their cutoffs are fitted on the same boards, views and rewards as the DQN:

- *own cutoffs*: opens both tiles unless the first one already leads to FAIL,
- *may stop early*: also passes the board after tile 4 if its score is very low (below 0.17).

The second rule was added after the first DQN results, to find out where the gain came from.

### Results

Budget 3 tiles, view 0, times on the Tesla T4 from `scorer/tile_cost.csv`. The network itself adds about 0.02 ms per choice on a CPU.

**Training boards, graded by agents and rules that have not seen them** (59 defective, 602 good)

| Policy | Found | Missed | Referred | Good rejected | Good referred | Tiles | Scoring, ms | With opening the photo, ms | Mean reward |
|---|---|---|---|---|---|---|---|---|---|
| All 9 tiles in one batch | 54 | 5 | 0 | 7 | 0 | - | 13.9 | 39.7 | 5.40 |
| Tile 4, then 7 | 53 | 6 | 0 | 6 | 0 | 1.94 | 7.8 | 33.7 | 6.79 |
| Tile 4, then the pin side | 54 | 5 | 0 | 7 | 0 | 1.94 | 7.8 | 33.7 | 6.91 |
| Own cutoffs | 55 | 4 | 0 | 11 | 0 | 1.92 | 7.7 | 33.6 | 6.91 |
| **May stop early** | 55 | 4 | 0 | 10 | 0 | 1.17 | 4.7 | 30.6 | **7.71** |
| **DQN** | 54.8 | 4.2 | 0 | 10.2 | 0 | 1.22 | 4.9 | 30.8 | **7.62** |
| Own cutoffs, with REFER | 53 | 4 | 2 | 8 | 8 | 1.94 | 7.8 | 33.7 | 6.80 |
| May stop early, with REFER | 55 | 3 | 1 | 7 | 27 | 1.18 | 4.8 | 30.6 | 7.36 |
| DQN, with REFER | 54.2 | 4.6 | 0.2 | 11.8 | 1.4 | 1.25 | 5.0 | 30.9 | 7.42 |

**Validation boards** (20 defective, 201 good). The scorer, v1.0 and their thresholds were chosen on them, so all rows look too good. The first four use those thresholds and gain the most.

| Policy | Found | Missed | Referred | Good rejected | Good referred | Tiles | Scoring, ms | With opening the photo, ms | Mean reward |
|---|---|---|---|---|---|---|---|---|---|
| v1.0 on the whole photo | 18 | 2 | 0 | 1 | 0 | - | 3.3 | 25.3 | 8.05 |
| All 9 tiles in one batch | 20 | 0 | 0 | 2 | 0 | - | 13.9 | 39.7 | 6.28 |
| Tile 4, then 7 | 20 | 0 | 0 | 2 | 0 | 1.94 | 7.8 | 33.6 | 7.79 |
| Tile 4, then the pin side | 20 | 0 | 0 | 2 | 0 | 1.94 | 7.8 | 33.6 | 7.79 |
| Own cutoffs | 20 | 0 | 0 | 6 | 0 | 1.90 | 7.7 | 33.5 | 7.28 |
| **May stop early** | 20 | 0 | 0 | 6 | 0 | 1.17 | 4.7 | 30.6 | **8.01** |
| **DQN** | 19.8 | 0.2 | 0 | 5.4 | 0 | 1.23 | 5.0 | 30.8 | **7.94** |
| Own cutoffs, with REFER | 20 | 0 | 0 | 4 | 2 | 1.92 | 7.7 | 33.6 | 7.40 |
| May stop early, with REFER | 20 | 0 | 0 | 4 | 7 | 1.19 | 4.8 | 30.6 | 7.79 |
| DQN, with REFER | 20 | 0 | 0 | 5.2 | 0.6 | 1.23 | 5.0 | 30.8 | 8.02 |

### What they show

- **The DQN learned a sensible policy.** On most boards it opens tile 4 and stops. It opens 1.2 tiles instead of 1.9 and finds as many defects as the rules of 07-C. On the unseen training boards its reward is 0.71 higher than that of "tile 4, then the pin side" (95% interval 0.24 to 1.25).
- **Reinforcement learning is not the reason.** The rule that may stop early, with two cutoffs, gets the same result: DQN minus rule is -0.09 on the unseen training boards (-0.48 to 0.32) and -0.08 on `val` (-0.49 to 0.33). The gain comes from stopping after one clean tile.
- **More good boards are rejected.** 10 instead of 7 of 602, and 5 instead of 2 of 201 on `val`. The rewards ask for this, because a missed defect costs far more than a rejected good board. So the DQN and the 07-C rules are not at the same operating point.
- **v1.0 is still faster** and has a similar reward on `val`. It finds 18 of 20 defects, the DQN 19 or 20.
- **REFER hardly matters.** The DQN almost never uses it.

### How stable this is

- The 5 seeds agree: 54 or 55 of 59 defects without REFER, reward 7.53 to 7.70. On `val`, one of the 5 misses a defect.
- The seeds share the same 59 defective boards, so the number of boards is the real limit. Finding 55 of 59 is compatible with a true recall of about 84% to 97%, and 20 of 20 with 84% to 100%. One missed defect changes the mean reward by 0.17 on the training boards and by 0.50 on `val`.
- The intervals above cover which boards were photographed, not the training of the scorer.
- The parts are not perfectly separate: the scorers that scored the other 4 parts had seen the graded part. The DQN itself never sees it.

### What 07-E must take into account

1. **The rule to beat is "may stop early".** Beating only the 07-C rules would credit reinforcement learning with a gain that two cutoffs also give.
2. **Equal recall.** Compare the number of rejected good boards and the time at the same recall. Both can be moved with `Rewards(...)`.
3. **Reward sensitivity.** `train_agent(boards, seed, allow_refer, rewards=...)`, `fit_rule(..., rewards=...)` and `grade(..., rewards=...)` all take other rewards.
4. **Test split.** Use the 5 saved agents without choosing one, and the cutoffs in `rule_cutoffs.json`. The test boards still have to be scored once by `scorer/`. The test split has not been used here.

## Task 07-E: final comparison and decision

The result and the reasons are in [RL_REPORT.md](RL_REPORT.md).

| File | Contents |
|---|---|
| `final_comparison.py` | The decision rule, the test (run once, on a T4) and the time measurement |
| `sensitivity.py` | Trains the DQN and fits the rules again with other rewards, on training boards only |
| `final/test/` | What every policy did on every test board, the results and the decision |
| `final/sensitivity.csv` | Results for 10 sets of rewards |
| `final/equal_recall.csv` | Good boards rejected at equal recall, on training and validation boards |
| `boards/test.npz` | Tile scores of the test boards |
