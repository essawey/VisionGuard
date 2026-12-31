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

- **Data:** VisA `pcb1` [1], CC BY 4.0. 1,004 good and 100 defective photos of one board type.
- **Split:** fixed for everyone in `splits/pcb1.csv`.

| Split | Good | Defective | Total |
|---|---|---|---|
| Train | 602 | 59 | 661 |
| Validation | 201 | 20 | 221 |
| Test | 201 | 21 | 222 |
| **Total** | **1,004** | **100** | **1,104** |

- **File check:** all 1,104 photos and all 100 defect masks open without an error, so no file was removed. Every photo is 1404 x 1070 pixels, and the models use 224 x 224.
- **Defect types:** the names come from the VisA labels. A board with two or more types is counted once, as mixed.

| Defect type | Train | Validation | Test | Total |
|---|---|---|---|---|
| Melt | 27 | 8 | 11 | 46 |
| Missing | 10 | 4 | 3 | 17 |
| Bent | 9 | 2 | 3 | 14 |
| Scratch | 8 | 3 | 3 | 14 |
| Mixed (two or more types) | 5 | 3 | 1 | 9 |
| **All defective boards** | **59** | **20** | **21** | **100** |

Every type is in all three splits, but most types have only 1 to 3 test boards. So results by type, such as those in [GAN/PHASE2_REPORT.md](GAN/PHASE2_REPORT.md), are only a rough guide.

- **Rules:** settings and thresholds are chosen on validation. The test split is for final results. Every released model follows `CONTRACT.md`, and the metrics are those of `evaluate.py`.
- **Reading the results:** with 21 test defects, one board is 5 points of recall. All intervals are 95% intervals.

## 3. Phase 1: baseline

### Classical machine learning

Hand-made features (edge directions [2] and colour histograms, 6,468 numbers per photo) with three simple models. Settings and thresholds were chosen on validation.

| Model | Defects found (of 21) | Good boards rejected (of 201) | PR-AUC |
|---|---|---|---|
| Logistic regression | 19 | 3 | 0.914 |
| SVM (RBF), three seeds | 19, 19, 19 | 12, 16, 13 | 0.809 (mean) |
| Random forest, three seeds | 19, 20, 20 | 27, 32, 34 | 0.668 (mean) |

Logistic regression is a strong simple baseline. The boards always lie in almost the same position, which helps such features.

### Deep learning

Models B and C are a ResNet-18 [3] pretrained on ImageNet [4]. Mean and standard deviation over three seeds, on test:

| Model | Recall | Good boards rejected | PR-AUC |
|---|---|---|---|
| A: CNN from scratch | 0.952 ± 0.082 | 6.3% ± 1.0 | 0.913 ± 0.053 |
| B: ResNet-18, frozen | 0.778 ± 0.027 | 5.1% ± 1.1 | 0.763 ± 0.023 |
| **C: ResNet-18, last block trained** | **0.968 ± 0.027** | **1.2% ± 0.3** | **0.989 ± 0.005** |

- **Pretraining alone is not enough.** The frozen network (B) is worse than the small CNN (A). Training the last block makes the difference.
- **Release v1.0** (model C, seed 0): 20 of 21 defects found, 2 of 201 good boards rejected.

**Training cost and speed.** Three seeds for each model, on a Tesla T4 GPU with 224 x 224 photos ([test_runs.csv](phase1_baseline/results/test_runs.csv)):

| | A: CNN from scratch | B: ResNet-18, frozen | C: ResNet-18, last block trained |
|---|---|---|---|
| Training time, 60 epochs with validation (mean) | 187 s | 152 s | 155 s |
| Parameters, total | 1,180,273 | 11,177,025 | 11,177,025 |
| Parameters, trained | 1,180,273 | 513 | 8,394,241 |
| Size of the weights (32-bit) | 4.7 MB | 44.7 MB | 44.7 MB |
| Time for one photo, mean (range) | 2.6 ms (2.1 to 3.1) | 4.8 ms (3.5 to 5.5) | 4.1 ms (3.3 to 5.2) |
| Photos per second, batches of 32 | 1,270 | 1,093 | 1,086 |
| Peak GPU memory, training | 1,018 MB | 305 MB | 401 MB |
| Peak GPU memory, one photo | 20 MB | 59 MB | 59 MB |

The time for one photo is the median of 50 runs after 10 warm-up runs, for the model only. B and C have the same network, so the difference between them is measurement noise. A is the smallest and fastest model, but needs the most memory to train, because all its layers are trained. C costs about the same as B and is much more accurate.

- **Defect location:** a U-Net [5] draws the suspected area. Test Dice 0.616, IoU 0.510. It touches 18 of 21 defects. The area is approximate and does not decide.

## 4. Phase 2: GAN

A DCGAN [6] learned from the 59 defective training photos. 66 of its 200 images passed a manual review. The same detector was then trained with equal compute and three seeds.

| Arm | Recall | Good boards rejected (mean, of 201) | PR-AUC |
|---|---|---|---|
| G0: real photos | 0.968 ± 0.055 | 7.0 | 0.972 ± 0.013 |
| **G1: real + ordinary transforms** | 0.984 ± 0.027 | **1.7** | **0.996 ± 0.000** |
| G2: G1 + GAN images | 1.000 ± 0.000 | 5.3 | 0.982 ± 0.016 |

**The GAN adds no measurable value beyond G1.** It finds one more defect in one of three seeds and rejects more good boards. The audit shows why this is plausible: a simple classifier separates GAN images from real ones perfectly, and all 66 images show the board in the same direction. Details: [GAN/PHASE2_REPORT.md](GAN/PHASE2_REPORT.md).

## 5. Phase 3: attacks

The attacker changes the digital photo by at most epsilon per pixel, in [0, 1] pixels. FGSM [7] is one step, PGD [8] takes ten. The full threat model is in [THREAT_MODEL.md](phase3_attacks/THREAT_MODEL.md).

- **v1.0 and gan_v1.0 fail completely at 1/255.** They miss all 21 defects and reject all 201 good boards. FGSM is already enough.
- **Hiding the weights does not help v1.0.** An attack made on our own ResNet-18, or one that only sees the score, also breaks it at 4/255.
- **Random noise is not the reason.** Noise at 8/255 costs v1.0 one more defect.

![Robustness curves](phase3_attacks/figures/robustness_curves.png)

## 6. Phase 4: defense

Full experiments: [phase4_defense.ipynb](phase4_defense/phase4_defense.ipynb). All test results and known problems: [model card](models/v2.0/MODEL_CARD.md).

### Training

v2.0 is a ResNet-18 with all layers trained for 30 epochs. Each batch contains clean photos and the same photos attacked with PGD (7 steps, 4/255).

Our first PGD model looked strong under attack, but it rejected 22% of the good boards on clean validation photos, including all those with the pins down. The reason is in the data: 58 of the 59 training defects have the pins down, so the model was relying too much on board orientation as a shortcut. We therefore rotate each photo by 180 degrees with probability 0.5, repeat defects 4 times, and repeat good boards with the pins down 2 times. This reduced the problem but did not remove it.

### Experiments and selection

Validation results, seed 0. FRR is the share of good boards rejected. PGD uses 10 steps at 4/255.

| Model | Training photos | Epochs | Clean recall / FRR | PGD recall / FRR | PGD AUROC |
|---|---|---|---|---|---|
| `baseline` | Clean, no rotation or rebalancing | 15 | 0.95 / 0.010 | 0.00 / 1.000 | 0.000 |
| `clean_deb` | Clean | 15 | 0.95 / 0.000 | 0.00 / 1.000 | 0.000 |
| `corr_deb` | Clean + corruptions | 15 | 0.95 / 0.015 | 0.00 / 1.000 | 0.000 |
| `fgsm_deb30` | Clean + FGSM | 30 | 1.00 / 0.055 | 0.00 / 1.000 | 0.000 |
| **`pgd_deb30`** | Clean + PGD | 30 | 0.90 / 0.025 | **0.70 / 0.174** | **0.868** |
| `pgdcorr_deb30` | Clean + PGD + corruptions | 30 | 0.90 / 0.030 | 0.70 / 0.139 | 0.845 |

The `baseline` is the one of Phase 4, not v1.0. The training budgets are not equal: the epochs differ, and `baseline` trains only `layer4` and `fc`, while the other models train all layers. But `fgsm_deb30` has the same epochs, layers and data balance as `pgd_deb30`, and PGD still breaks it.

**Selection rule**, written before the test and using validation only: clean recall at least 0.90 and clean FRR at most 0.10, then the highest AUROC under PGD at 4/255. If the AUROC is equal, the lower clean FRR is chosen.

1. **Method, mean of three seeds.** Both PGD models pass the limits. `pgd_deb30` has the higher AUROC (0.853 ± 0.017, against 0.817 ± 0.062 for `pgdcorr_deb30`). The difference is small compared with the variation between seeds.
2. **Seed.** Seed 0 passes the limits and has the highest AUROC. Seed 2 failed, with a clean FRR of 0.149, so the training does not give an acceptable model every time.

Latency was not used in the selection. For v2.0 it is 5.2 ms per photo (median, model only, Tesla T4 GPU).

### Four-way comparison

Defects found (of 21) / good boards rejected (of 201) on the test photos, at the released threshold of each model, without the REFER band ([four_way.csv](phase4_defense/four_way.csv)):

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

The attack results come from Phase 3 (Toqa). Her attack code is independent, but the test photos are the same. Held-out attacks were not used to train or choose v2.0. The thresholds use different costs: one missed defect counts as 5 rejected good boards in v2.0, and as 10 in v1.0 and gan_v1.0. The fourth arm, defended + GAN, is optional in the brief. We did not train it, because GAN augmentation gave no clear overall benefit beyond ordinary augmentation in Phase 2. It slightly improved recall, but it increased false rejects and reduced PR-AUC. gan_v1.0 also finds no defects under PGD. This result cannot be attributed only to the GAN images, because the training settings of the models differ.

- **Gain:** v2.0 still finds 15 of 21 defects at 4/255 (recall 0.71, 0.50 to 0.86).
- **Cost on clean photos:** one more missed defect and five more rejected good boards than v1.0.
- **Still weak:** at 8/255 it misses 12 of 21 defects. At 4/255 it rejects 30 of the 43 good boards with the pins down. It is harder to fool, but not fully robust.
- **Light:** on test it finds 57% of the defects in dark photos, and rejects 83% of the good boards in bright photos. The product includes a light check that refers images outside its configured lighting limits for human review.

### Calibration, REFER band and hardening

- **Temperature scaling (T = 1.53)** did not improve calibration on test: NLL went from 0.076 to 0.086 and ECE from 0.015 to 0.031.
- **REFER band:** on clean test photos, 21 of 222 boards would be referred for human review, and the missed defects go from 2 to 1. Under PGD at 4/255, 5 of 21 defects still pass, so the band is not a defense.
- **Hardening:** the model refuses an incorrect input tensor shape, pixels outside 0 to 1 and missing values. These checks are input validation, not an adversarial defense. They do not stop an attacker who stays inside the valid range.

## 7. Phase 5 (optional): reinforcement learning

An agent (DQN [12]) opened parts of the photo one by one to save time. On test it needs 5.21 ms per board, against 3.59 ms for v1.0 on the whole photo, and misses 2.2 defects on average, against 1. **It is not in the product.** Details: [RL_REPORT.md](phase5_rl/RL_REPORT.md).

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

## 13. References

1. Zou, Jeong, Pemula, Zhang, Dabeer. *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation.* ECCV 2022. [arXiv:2207.14315](https://arxiv.org/abs/2207.14315). (VisA dataset)
2. Dalal, Triggs. *Histograms of Oriented Gradients for Human Detection.* CVPR 2005. [doi:10.1109/CVPR.2005.177](https://doi.org/10.1109/CVPR.2005.177). (features of the classical models)
3. He, Zhang, Ren, Sun. *Deep Residual Learning for Image Recognition.* CVPR 2016. [arXiv:1512.03385](https://arxiv.org/abs/1512.03385). (ResNet-18)
4. Deng et al. *ImageNet: A Large-Scale Hierarchical Image Database.* CVPR 2009. [doi:10.1109/CVPR.2009.5206848](https://doi.org/10.1109/CVPR.2009.5206848). (pretraining data)
5. Ronneberger, Fischer, Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015. [arXiv:1505.04597](https://arxiv.org/abs/1505.04597). (defect location)
6. Radford, Metz, Chintala. *Unsupervised Representation Learning with Deep Convolutional Generative Adversarial Networks.* ICLR 2016. [arXiv:1511.06434](https://arxiv.org/abs/1511.06434). (DCGAN)
7. Goodfellow, Shlens, Szegedy. *Explaining and Harnessing Adversarial Examples.* ICLR 2015. [arXiv:1412.6572](https://arxiv.org/abs/1412.6572). (FGSM)
8. Madry, Makelov, Schmidt, Tsipras, Vladu. *Towards Deep Learning Models Resistant to Adversarial Attacks.* ICLR 2018. [arXiv:1706.06083](https://arxiv.org/abs/1706.06083). (PGD and adversarial training, sections 5 and 6)
9. Andriushchenko, Croce, Flammarion, Hein. *Square Attack: A Query-Efficient Black-Box Adversarial Attack via Random Search.* ECCV 2020. [arXiv:1912.00049](https://arxiv.org/abs/1912.00049). (held-out attack, section 6)
10. Guo, Pleiss, Sun, Weinberger. *On Calibration of Modern Neural Networks.* ICML 2017. [arXiv:1706.04599](https://arxiv.org/abs/1706.04599). (temperature scaling, section 6)
11. Kim. *Torchattacks: A PyTorch Repository for Adversarial Attacks.* 2020. [arXiv:2010.01950](https://arxiv.org/abs/2010.01950). (attack library of Phase 4, section 6)
12. Mnih et al. *Human-Level Control through Deep Reinforcement Learning.* Nature 518, 529-533, 2015. [doi:10.1038/nature14236](https://doi.org/10.1038/nature14236). (DQN)
13. Wilson. *Probable Inference, the Law of Succession, and Statistical Inference.* Journal of the American Statistical Association 22, 209-212, 1927. [doi:10.1080/01621459.1927.10502953](https://doi.org/10.1080/01621459.1927.10502953). (95% intervals of the recall)
