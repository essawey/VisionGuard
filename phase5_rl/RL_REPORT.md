# RL report: does reinforcement learning stay? (Task 07-E)

**Decision: drop it.** On the test boards the Deep Q-Network (DQN) is slower than v1.0 on the whole photo, misses more defects and rejects more good boards. A simple rule with two cutoffs is also faster than the DQN and finds as many defects. This negative result is a valid outcome of the project brief.

## Question

Can an agent that chooses which part of the board to inspect next reach the same defect recall at a lower inspection cost than simpler methods?

## Decision rule

It was written down before any tile of a test board was scored. It follows the decision gate of the brief. The DQN stays only if, against each of three rivals,

1. its measured time per board is lower, with the 95% interval completely below 0, and
2. it misses at most 1 more defect, as the mean of 5 agents.

The limit of 1 defect is our own choice for the "material increase" of the brief. The time does not change when a rival's cutoff is moved to reach equal recall.

| Rival | What it does |
|---|---|
| v1.0 | Looks once at the whole photo |
| May stop early | Opens tile 4 and passes the board if its score is below 0.17. Otherwise opens the tile at the pins |
| Tile 4, then the pin side | Opens both tiles unless the first one already shows a defect |

## Final test

Run once, on a Tesla T4: 21 defective and 201 good boards. The tile scorer, all cutoffs and all agents were fixed before. The DQN is the mean of 5 agents, none of them picked. Time is measured from the opened photo to the decision, and includes the DQN's own network.

| Policy | Found | Missed | Good rejected | Tiles | ms per board | Mean reward |
|---|---|---|---|---|---|---|
| **v1.0 on the whole photo** | **20** | **1** | **2** | - | **3.59** | **8.41** |
| All 9 tiles in one batch | 17 | 4 | 4 | 9 | 13.71 | 4.03 |
| Tile 4 only | 13 | 8 | 3 | 1.00 | 3.86 | 4.63 |
| Tile 4, then 7 | 17 | 4 | 3 | 1.93 | 7.37 | 5.68 |
| Tile 4, then the pin side | 17 | 4 | 3 | 1.93 | 7.36 | 5.68 |
| May stop early | 19 | 2 | 9 | 1.15 | 4.43 | 6.64 |
| **DQN** | **18.8** | **2.2** | **4.8** | 1.26 | **5.21** | **7.00** |

The 5 agents find 19, 19, 19, 20 and 17 defects. 95% intervals of the recall: v1.0 77% to 99%, DQN 70% to 97%, may stop early 71% to 97%.

| DQN compared with | Time difference, ms (95% interval) | More defects missed | Faster? | Not materially worse? | Passes? |
|---|---|---|---|---|---|
| May stop early | +0.77 (0.57 to 0.99) | 0.2 | no | yes | **no** |
| Tile 4, then the pin side | -2.15 (-2.44 to -1.83) | -1.8 | yes | yes | yes |
| v1.0 on the whole photo | +1.62 (1.36 to 1.89) | 1.2 | no | no | **no** |

The DQN had to pass against all three.

### Two versions with REFER

They may send a board to a person. They were not part of the decision.

| Policy | Found | Missed | Defects referred | Good rejected | Good referred | ms per board | Mean reward |
|---|---|---|---|---|---|---|---|
| May stop early, with REFER | 16 | 1 | 4 | 3 | 13 | 4.58 | 6.76 |
| DQN, with REFER | 19 | 1.4 | 0.6 | 5 | 0.8 | 5.21 | 7.27 |

## Equal defect recall

Every policy keeps the tiles it opened, and only the cutoff on their highest score is moved until it finds the given share of the defects. The table shows how many good boards are then rejected.

| Policy | Test, 90% | Test, 95% | Test, 100% | Training\*, 90% | Training\*, 95% |
|---|---|---|---|---|---|
| **v1.0 on the whole photo** | **0** | **1** | **2** | - | - |
| All 9 tiles in one batch | 6 | 6 | 12 | 6 | 19 |
| Tile 4, then the pin side | 5 | 5 | 10 | 7 | 17 |
| May stop early | 5 | 10 | 40 | 10 | 16 |
| DQN | 4.8 | 5.8 | 14.6 | 9.8 | 28.6 |
| Good boards in total | 201 | 201 | 201 | 602 | 602 |

\* Training boards graded by policies that have not seen them (59 defects). v1.0 was trained on these boards, so it has no fair result there.

- At 95% recall v1.0 rejects 1 good board and the DQN 5.8.
- Between the DQN and "may stop early" there is no clear winner: the DQN is better on the test boards at 95%, and the rule is better on the training boards.

## Reward sensitivity

The rewards in the brief are examples. One reward at a time was changed. Each time the DQN was trained again (3 seeds, 5 parts of the training boards) and the cutoffs of the rule were fitted again with the same rewards. All results are for training boards that the policy had not seen: 59 defective and 602 good.

| Rewards | DQN: found / good rejected / tiles | May stop early: found / good rejected / tiles | DQN minus rule, mean reward (95% interval) |
|---|---|---|---|
| Standard | 54.8 / 10.2 / 1.22 | 55 / 10 / 1.17 | -0.09 (-0.48 to 0.32) |
| Missed defect -20 | 51.7 / 6.0 / 1.14 | 55 / 7 / 1.15 | -0.09 (-0.25 to 0.06) |
| Missed defect -50 | 53.3 / 8.7 / 1.19 | 55 / 7 / 1.18 | -0.23 (-0.52 to 0.01) |
| Missed defect -200 | 55.7 / 15.3 / 1.32 | 56 / 34 / 1.13 | 0.55 (-0.20 to 1.44) |
| Missed defect -500 | 56.7 / 35.0 / 1.88 | 57 / 37 / 1.15 | **-0.90 (-1.85 to -0.03)** |
| False reject -5 | 55.7 / 15.0 / 1.20 | 56 / 34 / 1.13 | 0.31 (-0.16 to 0.82) |
| False reject -50 | 53.3 / 7.7 / 1.23 | 55 / 7 / 1.18 | **-0.39 (-0.78 to -0.08)** |
| Tile -0.2 | 55.7 / 10.7 / 2.19 | 55 / 10 / 1.17 | -0.12 (-0.50 to 0.34) |
| Tile -3 | 54.7 / 12.3 / 1.14 | 55 / 10 / 1.15 | -0.12 (-0.66 to 0.41) |
| Refer -1, both may refer | 53.7 / 8.3 / 1.23 | 53 / 6 / 1.20 | 0.08 (-0.28 to 0.39) |

With "Refer -1", the DQN refers 1.3 defective and 6.3 good boards, and the rule refers 3 and 28.

- **No choice of rewards makes the DQN clearly better than the rule.** In 8 of 10 cases the interval includes 0. In the other 2 the rule is better.
- **The rewards do change the behaviour.** The more a missed defect costs, the more defects are found and the more good boards are rejected.
- The DQN does earn more than "tile 4, then the pin side" in 7 of 10 cases. The other 3 are undecided. All numbers are in `final/sensitivity.csv`.
- **On the test boards the rewards cannot turn the result against v1.0 for the agents we have.** v1.0 misses fewer defects, rejects fewer good boards and takes less time, so it wins whatever each of these costs. Agents trained with other rewards were not tested.

## Why reinforcement learning does not help here

1. **There is nothing cheaper to look at.** One tile costs as much computation as v1.0 on the whole photo, because both are 224 x 224 pixels. Opening even one tile (3.86 ms) already takes longer than v1.0 (3.59 ms).
2. **There is little to decide.** Most defects show in tile 4 or in the tile at the pins. The DQN's most common choice is to open tile 4 and stop (69% of the test boards).
3. **The gain comes from stopping early**, and two cutoffs can do that as well.
4. **The agent costs time itself.** On boards where one tile is opened, the DQN needs about 0.3 ms more than the rules. It also opens slightly more tiles than "may stop early".

RL could become useful if the photos were much larger, so that one look at the whole board is expensive, and if defects could be anywhere. That would need new data and a new test.

## Limits of this result

- **Few defects.** The test has 21 defective boards, so one board changes the recall by 5 points. The lower recall of the DQN against v1.0 is not proven by these numbers alone. The time difference is clear.
- **The test results of v1.0 were already known** from Task 02-F when the decision rule was written.
- **"May stop early" was added after the first DQN results** on training and validation boards, but before the test.
- **The tile scorer was too good on validation.** With all 9 tiles it finds 20 of 20 defects there and 17 of 21 on the test, because its threshold was chosen on validation.
- **v1.0 may profit from the photos.** In pcb1, good and defective boards differ in light and direction, and v1.0 sees the whole photo. It is not known how much of its result comes from that. The tile policies are not free of this either.
- **One product only.** Everything here is for pcb1 and the T4.

## Repeat it

From the repository folder. None of these commands uses the photos or a GPU:

```
python -m phase5_rl.final_comparison --show     # the test results again
python -m phase5_rl.sensitivity show            # the sensitivity results again
```

The final test itself stops if it was already run.
