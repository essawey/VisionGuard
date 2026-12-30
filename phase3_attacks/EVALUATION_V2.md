# Independent evaluation of v2.0 (Task 04-J)

**Result: v2.0 is much harder to fool than v1.0, but it is not safe.** At 4/255 it still finds 15 of 21 defects, where v1.0 finds none. At 8/255 it misses more than half.

Test split: 21 defective and 201 good boards. Threshold 0.2116, as released. We did not train or tune v2.0. The attack code is our own and does not use the library of Phase 4.

## Standard attacks

| Photos | Budget | Defects found | Recall (95% interval) | Good boards rejected |
|---|---|---|---|---|
| Clean | 0 | 19 of 21 | 0.90 (0.71 to 0.97) | 7 of 201 |
| FGSM | 1/255 | 18 | 0.86 (0.65 to 0.95) | 7 |
| FGSM | 2/255 | 17 | 0.81 (0.60 to 0.92) | 12 |
| FGSM | 4/255 | 16 | 0.76 (0.55 to 0.89) | 29 |
| FGSM | 8/255 | 14 | 0.67 (0.45 to 0.83) | 37 |
| PGD-10 | 1/255 | 17 | 0.81 (0.60 to 0.92) | 8 |
| PGD-10 | 2/255 | 17 | 0.81 (0.60 to 0.92) | 14 |
| PGD-10 | 4/255 | 15 | 0.71 (0.50 to 0.86) | 30 |
| PGD-10 | 8/255 | 9 | 0.43 (0.24 to 0.63) | 57 |

The clean and PGD recall agree with the model card of v2.0.

## Held-out attacks

Phase 4 did not use these attacks for training or for choosing the model.

| Attack | Budget | Defects found | Good boards rejected |
|---|---|---|---|
| PGD, 100 steps, 5 starts | 2/255 | 17 of 21 | 14 of 201 |
| PGD, 100 steps, 5 starts | 4/255 | 15 | 30 |
| PGD with the L2 norm | length 0.5 | 16 | 11 |
| PGD with the L2 norm | length 1.0 | 15 | 24 |
| PGD with the L2 norm | length 2.0 | 10 | 64 |
| Square attack, no gradient, 1,000 questions | 4/255 | 17 | 10 |
| PGD-10, saved as an 8-bit picture | 4/255 | 15 | 30 |

v1.0 misses all 21 defects and rejects all 201 good boards in every row of this table.

- **PGD with 10 times more steps and 5 starts is not stronger than PGD-10.** So the result does not come from a weak attack.
- **The attack without gradients is weaker than PGD.** We see no sign that the model hides its gradient.
- **The defense also helps against a norm that it was not trained for** (L2), but at length 2.0 it misses 11 of 21 defects.

## Transfer attacks

PGD photos made on our small CNN, on our ResNet-18 and on v1.0, at 4 and 8/255, change neither the recall (19 of 21) nor the good boards rejected (7 of 201).

## With the REFER band

| Photos | Defects: failed / referred / passed | Good boards: passed / referred / failed |
|---|---|---|
| Clean | 18 / 2 / 1 | 181 / 19 / 1 |
| PGD-10, 4/255 | 14 / 2 / 5 | 164 / 25 / 12 |
| PGD-10, 8/255 | 8 / 4 / 9 | 144 / 5 / 52 |

The band helps on clean photos. Under attack it catches few of the missed defects, because the attack moves the score past the band. Do not count it as a defense.

## Main weakness: boards with the pins down

At 4/255 (PGD-10), v2.0 rejects **30 of the 43** good boards with the pins down, and **0 of the 158** with the pins up. On clean photos, all 7 rejected good boards have the pins down too.

In the training photos, almost all defective boards have the pins down. Phase 4 found this problem and reduced it, but our test shows that a part of it is still there. The average number of rejected good boards (15%) hides it.

Only one defective test board has the pins up (`083`). Its score falls from 0.98 to 0.03 at 4/255. One board proves nothing, but it should be checked with more data.

![v2.0 under attack](figures/gallery_v2.0.png)

## Failures by defect type (PGD-10, 4/255)

| Type | Boards | Missed clean | Missed attacked |
|---|---|---|---|
| Melt | 11 | 1 | 3 |
| Bent | 3 | 0 | 2 |
| Missing | 3 | 0 | 0 |
| Scratch | 3 | 1 | 1 |
| Mixed | 1 | 0 | 0 |

The groups are too small to compare the types. Two of the lost defects (`011` and `078`) end just below the threshold.

## Cost on clean photos

Compared with v1.0, v2.0 misses 1 more defect (2 against 1) and rejects 5 more good boards (7 against 2).

## Recommendation

- **Use v2.0, not v1.0**, if someone could change the photos. The clean cost is small and the gain is large.
- Say "harder to fool with small digital changes". Do not say "robust" or "secure" without the budget.
- Next step for the defense: more photos of good boards with the pins down, and of defective boards with the pins up.

## Limits

- 21 defects give wide intervals. One board is 5 points of recall.
- One released model, one seed.
- Phase 4 used the same test split for its own final test. The attacks are independent, the photos are not.
- If v2.0 is trained again because of these results, tune it on validation only. The test split is then no longer fully new for the next model.
- The physical world, other boards and other cameras are not tested.
