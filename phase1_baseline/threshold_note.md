# Threshold note for v1.0 (Task 02-E)

**Decision:** v1.0 is Arm C, seed 0, with threshold **0.6256**. A board with a score at or above it is rejected as defective.

On validation (20 defective and 201 good boards) this finds 18 of 20 defects and rejects 1 of 201 good boards. The test split was not used.

## Why Arm C, seed 0

Arm C has the best mean validation PR-AUC (0.938, against 0.852 for Arm A and 0.835 for Arm B). Seed 0 has the best validation PR-AUC of its three seeds.

## Cost rule

A missed defect reaches the customer. A good board that is rejected only needs a second look. So a missed defect must cost more.

- One missed defect counts as **10** false rejects.
- The threshold is the one with the lowest total cost on validation: `10 x missed defects + false rejects`.

**The 10 is an assumption, not a measured cost.** With real prices it would be (cost of a missed defect) / (cost of rechecking one good board).

## What other costs would give

| Seed | Miss cost | Threshold | Defects found | Good boards rejected |
|---|---|---|---|---|
| **0 (v1.0)** | **1 to 10** | **0.6256** | **18 / 20** | **1 / 201** |
| 0 | 11 or more | 0.0160 | 20 / 20 | 21 / 201 |
| 1 | 2 to 16 | 0.1969 | 18 / 20 | 1 / 201 |
| 1 | 23 or more | 0.0058 | 20 / 20 | 39 / 201 |
| 2 | 2 to 24 | 0.7803 | 18 / 20 | 1 / 201 |
| 2 | 25 or more | 0.0041 | 20 / 20 | 49 / 201 |

For seed 1, a miss cost of 17 to 22 gives 19 / 20 defects found and 17 / 201 good boards rejected.

## Why not the lower threshold

- It finds 2 more defects but rejects 20 more good boards out of 201.
- It lies in a crowded area: three good boards score within 0.002 of it, so a tiny change in the scores changes the decisions. Below 0.6256, the next validation score is 0.378.

## Limits

- About 1 in 10 defects is missed on validation. All three seeds miss the same two boards, `Anomaly/063` (melt) and `Anomaly/086` (scratch), although both defects are visible by eye.
- 10 is the last whole number that gives this threshold for seed 0. At 11 the lower one wins.
- With only 20 defects, one board changes recall by 5 points.
- 0.6256 is exactly the score of one defective validation board (`Anomaly/084`). A similar board with a slightly lower score would be missed.
- The threshold is fixed before the test split is used, and is not changed after it.
