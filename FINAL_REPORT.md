# VisionGuard AI: final report

## 1. Summary

VisionGuard AI takes a photo of a circuit board and answers PASS, FAIL or REFER (a person must check it). It shows a score and the suspected area, and saves every decision.

We built it in stages. Each stage had to show a measured gain over the one before.

| Stage | Question | Answer |
|---|---|---|
| 1. CNN and transfer learning | Does a pretrained network beat a network trained from scratch? | **Yes**, when its last block is trained too |
| 2. GAN | Do synthetic defects help beyond ordinary transforms? | **No** |
| 3. Attacks | Can small changes fool the model? | **Yes**, completely, at 1/255 |
| 4. Defense | Does adversarial training help? | **Yes**: 15 of 21 defects found at 4/255, instead of 0 |
| 5. Reinforcement learning (optional) | Does it save inspection time? | **No**, dropped |

The product uses the defended model v2.0.

## 2. Data and rules

- **Data:** VisA `pcb1`, CC BY 4.0. 1,004 good and 100 defective photos of one board type.
- **Split:** fixed for everyone in `splits/pcb1.csv`.

| Split | Good | Defective | Total |
|---|---|---|---|
| Train | 602 | 59 | 661 |
| Validation | 201 | 20 | 221 |
| Test | 201 | 21 | 222 |

- **Rules:** settings and thresholds are chosen on validation. The test split is for final results. Every released model follows `CONTRACT.md`, and the metrics are those of `evaluate.py`.
- **Reading the results:** with 21 test defects, one board is 5 points of recall. All intervals are 95% intervals.

## 3. Phase 1: baseline

### Classical machine learning

Hand-made features (edge directions and colour histograms, 6,468 numbers per photo) with three simple models. Settings and thresholds were chosen on validation.

| Model | Defects found (of 21) | Good boards rejected (of 201) | PR-AUC |
|---|---|---|---|
| Logistic regression | 19 | 3 | 0.914 |
| SVM (RBF), three seeds | 19, 19, 19 | 12, 16, 13 | 0.809 (mean) |
| Random forest, three seeds | 19, 20, 20 | 27, 32, 34 | 0.668 (mean) |

Logistic regression is a strong simple baseline. The boards always lie in almost the same position, which helps such features.

### Deep learning

Mean and standard deviation over three seeds, on test:

| Model | Recall | Good boards rejected | PR-AUC |
|---|---|---|---|
| A: CNN from scratch | 0.952 ± 0.082 | 6.3% ± 1.0 | 0.913 ± 0.053 |
| B: ResNet-18, frozen | 0.778 ± 0.027 | 5.1% ± 1.1 | 0.763 ± 0.023 |
| **C: ResNet-18, last block trained** | **0.968 ± 0.027** | **1.2% ± 0.3** | **0.989 ± 0.005** |

- **Pretraining alone is not enough.** The frozen network (B) is worse than the small CNN (A). Training the last block makes the difference.
- **Release v1.0** (model C, seed 0): 20 of 21 defects found, 2 of 201 good boards rejected.
- **Defect location:** a U-Net draws the suspected area. Test Dice 0.616, IoU 0.510. It touches 18 of 21 defects. The area is approximate and does not decide.

## 4. Phase 2: GAN

A DCGAN learned from the 59 defective training photos. 66 of its 200 images passed a manual review. The same detector was then trained with equal compute and three seeds.

| Arm | Recall | Good boards rejected (mean, of 201) | PR-AUC |
|---|---|---|---|
| G0: real photos | 0.968 ± 0.055 | 7.0 | 0.972 ± 0.013 |
| **G1: real + ordinary transforms** | 0.984 ± 0.027 | **1.7** | **0.996 ± 0.000** |
| G2: G1 + GAN images | 1.000 ± 0.000 | 5.3 | 0.982 ± 0.016 |

**The GAN adds no measurable value beyond G1.** It finds one more defect in one of three seeds and rejects more good boards. The audit shows why this is plausible: a simple classifier separates GAN images from real ones perfectly, and all 66 images show the board in the same direction. Details: [GAN/PHASE2_REPORT.md](GAN/PHASE2_REPORT.md).

## 5. Phase 3: attacks

The attacker changes the digital photo by at most epsilon per pixel, in [0, 1] pixels. FGSM is one step, PGD takes ten. The full threat model is in [THREAT_MODEL.md](phase3_attacks/THREAT_MODEL.md).

- **v1.0 and gan_v1.0 fail completely at 1/255.** They miss all 21 defects and reject all 201 good boards. FGSM is already enough.
- **Hiding the weights does not help v1.0.** An attack made on our own ResNet-18, or one that only sees the score, also breaks it at 4/255.
- **Random noise is not the reason.** Noise at 8/255 costs v1.0 one more defect.

![Robustness curves](phase3_attacks/figures/robustness_curves.png)

## 6. Phase 4: defense

v2.0 is a ResNet-18 trained with PGD photos at 4/255. During this work we found that 58 of the 59 training defects have the pins down, so a model can learn the direction instead of the defect. Rotation and balancing reduced this problem.

### Four-way comparison

Defects found (of 21) / good boards rejected (of 201), at the released threshold of each model:

| Photos | Baseline v1.0 | GAN gan_v1.0 | **Defended v2.0** |
|---|---|---|---|
| Clean | 20 / 2 | 21 / 3 | 19 / 7 |
| PGD, 1/255 | 0 / 201 | 0 / 201 | **17 / 8** |
| PGD, 2/255 | 0 / 201 | 0 / 201 | **17 / 14** |
| PGD, 4/255 | 0 / 201 | 0 / 201 | **15 / 30** |
| PGD, 8/255 | 0 / 201 | 0 / 201 | **9 / 57** |
| Held-out: PGD, 100 steps, 5 starts, 4/255 | 0 / 201 | 0 / 201 | **15 / 30** |
| Held-out: PGD with the L2 norm, length 1.0 | 0 / 201 | 0 / 201 | **15 / 24** |
| Held-out: Square attack (no gradient), 4/255 | 0 / 201 | 0 / 201 | **17 / 10** |

Held-out attacks were not used to train or choose v2.0. The fourth arm, defended + GAN, is optional in the brief. We did not train it, because the GAN gave no gain in Phase 2 and none against attacks.

- **Gain:** v2.0 still finds 15 of 21 defects at 4/255 (recall 0.71, 0.50 to 0.86).
- **Cost on clean photos:** one more missed defect and five more rejected good boards than v1.0.
- **Still weak:** at 8/255 it misses 12 of 21 defects. At 4/255 it rejects 30 of the 43 good boards with the pins down.
- **Light:** on test it finds 57% of the defects in dark photos, and rejects 83% of the good boards in bright photos. The product sends such photos to a person.

**Selection rule**, written before the test: clean recall at least 0.90 and at most 10% of good boards rejected on validation, then the highest AUROC under PGD at 4/255. Speed was not used to choose, because all candidates are a ResNet-18.

## 7. Phase 5 (optional): reinforcement learning

An agent (DQN) opened parts of the photo one by one to save time. On test it needs 5.21 ms per board, against 3.59 ms for v1.0 on the whole photo, and misses 2.2 defects on average, against 1. **It is not in the product.** Details: [RL_REPORT.md](phase5_rl/RL_REPORT.md).

## 8. Product

| Step of the brief | In the product |
|---|---|
| Intake | Upload page and `POST /inspect`, with checks of format, size and light |
| Predict | v2.0 with fixed preprocessing |
| Decide | PASS below 0.2008, FAIL from 0.2278, REFER between them |
| Explain | Red outline, score and a caution |
| Record | Model version, threshold, time, decision and the answer of the reviewer, in SQLite |
| Monitor | Page with outcomes and processing times |

**Same answers as the research code.** We sent all 222 test photos through the API. The largest score difference is below 0.000001, and all 222 were saved.

| Test boards | PASS | REFER | FAIL |
|---|---|---|---|
| 21 defective | 1 | 2 | 18 |
| 201 good | 181 | 19 | 1 |

A full request takes 175 ms (median) on an Apple M5 without Docker, including the U-Net, the report picture and the database. Another program was running at the same time, so this is not a best case.

**Commercial view.** The value is repeatable checks, a saved history and fewer boards for a person to look at: 21 of 222 in this test. It could be sold as a local licence or per inspection. It is **not ready for a factory**: that needs photos from the customer, a pilot and new validation for each board and camera.

## 9. Evaluation matrix

| Phase | Comparison | Result | Evidence |
|---|---|---|---|
| 1 | Classical, scratch, frozen, partly trained | Partly trained ResNet-18 is best | `phase1_baseline/results/` |
| 2 | G0, G1, G2 | GAN gives no gain beyond G1 | `GAN/results/ablation/` |
| 3 | Clean, FGSM, PGD | v1.0 and gan_v1.0 fail at 1/255 | `phase3_attacks/results/` |
| 4 | Undefended, defended | Large gain under attack, small clean cost | `phase4_defense/four_way.csv` |
| 5 | Full photo, rules, DQN | DQN dropped | `phase5_rl/final/` |
| Product | Research code, API | Same scores and decisions | `product/release_check.json` |

## 10. Answer to the research question

*How does GAN-assisted augmentation affect clean detection and adversarial robustness when defect data is scarce?*

In our test with 59 training defects, it helps neither. On clean photos, ordinary transforms do at least as well. Under attack, the GAN-augmented model fails at the smallest budget, like the baseline. Only adversarial training made the model harder to fool. This holds for one GAN, one board type and 21 test defects.

## 11. Risks and limits

| Risk | What we did | What remains |
|---|---|---|
| Few defects | Intervals, three seeds where possible | 21 test defects, wide intervals |
| Data licence | Only VisA (CC BY 4.0) | The rights of the ImageNet weights must be checked before a sale |
| GAN images not realistic | Manual review, audit, tests on real photos only | No record of a second reviewer |
| Too strong claims about the defense | Norm, budget and held-out attacks are stated | Physical attacks not tested |
| Overconfident scores | REFER band. Temperature scaling was tried | Calibration did not improve on test, and an attack can move a score past REFER |
| New cameras, boards or light | Light check in the product | Not tested, a pilot is needed |
| Direction bias (pins down) | Found and reduced | Still visible under attack |
| Unsafe automatic rejection | Human review and saved history | No login, local use only |

- The test split was used in every phase, so it is no longer completely new. Two pairs of similar good boards are split between train and test (0042/0043 and 0187/0188).
- v1.0 and v2.0 are single models with one seed.

## 12. Who did what

| Part | Owner |
|---|---|
| Coordination and product | Mohamed Essawey |
| Phase 1 and Phase 5 | Menna Marzouk |
| Phase 2 | Wadoud Saleh |
| Phase 3 | Toqa Hamdy |
| Phase 4 | Aya Tawfiq |
