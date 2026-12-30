# Model card: VisionGuard robust model v2.0

**Model:** ResNet-18, `pgd_deb30`, seed 0. Meets the validation criteria.

**Use:** finding defects on one board type (VisA pcb1), with a human reviewer for the REFER cases. It is not for other boards or cameras, and not for rejecting boards without any human control.

**Data:** VisA pcb1 (Zou et al., ECCV 2022), licence CC BY 4.0, from the [AWS Open Data registry](https://registry.opendata.aws/visa/). Train 661, validation 221, test 222 images. Split hash `1ca7ad8eaadea5ecbf554f2e7d834462`.

**Training:** adversarial training. Each batch has clean images and the same images attacked with PGD (L-infinity, 4/255, 7 steps). All the layers are trained for 30 epochs. Each image has a 50% chance to be rotated by 180 degrees. Defects are repeated 4 times and good boards with the pins down 2 times. No GAN images. The saved epoch has the best average of two validation PR-AUC values: clean, and PGD 4/255 with 10 steps. Both use the validation images and their rotated copies.

**Input:** RGB images, 224x224, resized with PIL bilinear, pixel values from 0 to 1. The normalization is inside the model.

**Files:** `model.pt` (weights), `config.json` (thresholds and temperature) and `visionguard_model.py` (code to load the model and get a decision).

**Selection:** I chose the model in two steps, on validation only. The rule is: clean recall at least 0.90, false reject rate at most 0.10, then the best AUROC under PGD 4/255.
1. I compared `pgd_deb30` and `pgdcorr_deb30` (PGD + corruptions) with the mean of three seeds. Both pass the limits. `pgd_deb30` has the higher AUROC under PGD (0.853 against 0.817).
2. From the three seeds of `pgd_deb30`, I chose seed 0. It passes the limits and has the best AUROC under PGD.

Latency was not used to choose.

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

These results use one threshold (pass or fail), without the REFER band. With the band, 21 of the 222 clean test boards (9.5%) would be referred for human review.

**Latency:** the median model inference time is 5.2 ms per image on a Tesla T4 GPU (100 runs, after 10 warm-up runs).

**Attacks tested:** digital, white-box, L-infinity. PGD with 10 steps at 1, 2, 4 and 8/255, and 50 steps with 3 starts at 4/255. These are my own tests. Not tested: physical attacks.

**Independent evaluation:** done by Toqa (Phase 3) with her own attack code, on the same 222 test images. The clean and PGD recall agree with this card. The recall and the false reject rate did not change under the transfer attacks that she tested (PGD images made on three other models, at 4/255 and 8/255). Details: `phase3_attacks/EVALUATION_V2.md`.

| Attack | Defects found (of 21) | Good boards rejected (of 201) |
|---|---|---|
| PGD, 100 steps, 5 starts, 4/255 | 15 | 30 |
| PGD with the L2 norm, length 1.0 | 15 | 24 |
| PGD with the L2 norm, length 2.0 | 10 | 64 |
| Square attack (no gradient), 4/255 | 17 | 10 |

**Team comparison.** Defects found (of 21) / good boards rejected (of 201), on the same 222 test images:

| Images | Baseline v1.0 | GAN gan_v1.0 | Defended v2.0 |
|---|---|---|---|
| clean | 20 / 2 | 21 / 3 | 19 / 7 |
| PGD 4/255 | 0 / 201 | 0 / 201 | 15 / 30 |

Under PGD 4/255, v2.0 is the only one of the three models that still finds defects. On clean images it is slightly weaker than the other two. These numbers also use one threshold, without the REFER band. The thresholds use different costs: a missed defect costs 5 times more than a rejected good board in v2.0, and 10 times more in v1.0 and gan_v1.0. Full table: `phase4_defense/four_way.csv`.

**Calibration:** temperature scaling (T = 1.530) improved only the validation NLL. The other values became worse, so the score should not be read as an exact probability.

| Images | NLL before | NLL after | ECE before | ECE after |
|---|---|---|---|---|
| Validation | 0.146 | 0.135 | 0.013 | 0.032 |
| Test | 0.076 | 0.086 | 0.015 | 0.031 |

**Known problems**
- Almost all the training defects have the pins down (58 of 59), so results for pins-up defects are not reliable.
- Under PGD 4/255 it rejects 30 of the 43 good boards with the pins down, and 0 of the 158 with the pins up.
- Rotation and balancing were used together, so their separate effects are not known.
- Under attack the model still misses defects and rejects good boards.
- Light is a problem: on the test set, the recall falls to 57% in dark images, and 83% of the good boards are rejected in bright images.
- The test set has only 21 defects, so the intervals are wide.
- Two pairs of similar good boards are split between train and test (0042/0043 and 0187/0188).
- The released model is one selected seed, so its test results are from one seed only.
- Validation was used many times (epoch, model, seed, threshold, temperature and REFER band), so the validation results can be too optimistic.
- The REFER band was not tested with human reviewers. It is not a defense against attacks, because an attack can move the score out of the band.
