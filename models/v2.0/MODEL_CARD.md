# Model card: VisionGuard robust model v2.0

**Model:** ResNet-18, `pgd_deb30`, seed 0. Passed the validation rule: True.

**Use:** finding defects on one board type (VisA pcb1), with a person checking the unsure cases. It is not for other boards or cameras, and not for rejecting boards without any human control.

**Data:** VisA pcb1, licence CC BY 4.0. Train 661, validation 221, test 222 images. Split hash `1ca7ad8eaadea5ecbf554f2e7d834462`.

**Decision:** PASS below 0.2008, FAIL from 0.2278, REFER between them. Single threshold 0.2116, temperature 1.530. The costs (missed 5, rejected 1, referred 0.25) are assumptions.

**Test results** (one threshold, 95% interval)

| Test | Recall | False reject rate | AUROC |
|---|---|---|---|
| clean | 0.90 (0.71 to 0.97) | 0.03 (0.02 to 0.07) | 0.988 |
| rotated | 0.95 (0.77 to 0.99) | 0.02 (0.01 to 0.05) | 0.982 |
| dark | 0.57 (0.37 to 0.76) | 0.12 (0.09 to 0.18) | 0.913 |
| bright | 1.00 (0.85 to 1.00) | 0.83 (0.77 to 0.88) | 0.992 |
| blur | 0.90 (0.71 to 0.97) | 0.17 (0.12 to 0.23) | 0.977 |
| noise | 0.90 (0.71 to 0.97) | 0.03 (0.01 to 0.06) | 0.988 |
| jpeg | 0.90 (0.71 to 0.97) | 0.03 (0.02 to 0.07) | 0.987 |
| PGD 1/255 | 0.81 (0.60 to 0.92) | 0.04 (0.02 to 0.08) | 0.976 |
| PGD 2/255 | 0.81 (0.60 to 0.92) | 0.07 (0.04 to 0.11) | 0.964 |
| PGD 4/255 | 0.71 (0.50 to 0.86) | 0.15 (0.11 to 0.21) | 0.931 |
| PGD 8/255 | 0.43 (0.24 to 0.63) | 0.28 (0.23 to 0.35) | 0.745 |
| strong PGD 4/255 | 0.71 (0.50 to 0.86) | 0.15 (0.11 to 0.21) | 0.929 |

On clean test images, 9.5% of the boards go to a person. One image takes 5.2 ms on cuda.

**Attacks tested:** digital, white-box, L-infinity. PGD with 10 steps at 1, 2, 4 and 8/255, and 50 steps with 3 starts at 4/255. Not tested: physical attacks and other norms.

**Independent evaluation:** Done in Phase 3, see `phase3_attacks/EVALUATION_V2.md`. The clean and PGD recall agree with this card. It also covers the L2 norm, a gradient-free attack and transfer attacks.

**Known problems**
- Almost all the training defects have the pins down (58 of 59), so results for pins-up defects are not reliable.
- Under attack the model still misses defects and rejects good boards.
- On validation it rejects most good boards when the image is brighter.
- The test set has only 21 defects, so the intervals are wide.
- Two pairs of similar good boards are split between train and test (0042/0043 and 0187/0188).
- The refer band was not tested with real people.
