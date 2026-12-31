# Phase 2: GAN augmentation (Tasks 03-C to 03-H, 08-C)

**Verdict: no. The GAN images add no measurable value beyond ordinary transforms.** The GAN is not part of the product.

## Question

Do synthetic defects make the detector better on real photos? The training data has only 59 defective boards.

## Method

A DCGAN was trained on the 59 defective training photos (see [Readme.md](Readme.md)). It made 200 images, and a manual review accepted 66 of them. The accepted images are in `generated_samples/synthetic/epoch_1000_seed42/accepted/`.

Then the same detector was trained on three data sets:

| Arm | Training data |
|---|---|
| G0 | 661 real photos |
| G1 | Real photos with ordinary transforms (flips, brightness 0.9 to 1.1) |
| G2 | G1 plus the 66 accepted GAN images |

- **Recipe:** the reference recipe of `CONTRACT.md`: ResNet-18, 20 epochs, best epoch by validation PR-AUC.
- **Same compute:** every arm makes 420 weight updates. In G2 the GAN images replace a part of the real photos of an epoch.
- **Seeds:** 0, 1 and 2.
- **Threshold:** lowest cost on validation, one missed defect = 10 false rejects.
- **Test:** 21 defective and 201 good real photos. No GAN image is in validation or test.

## Quality audit

Distances use ImageNet features of a ResNet-18. A small distance means similar images.

| Check | Real training defects | GAN images |
|---|---|---|
| Median distance to the nearest real training defect | 0.016 | 0.056 |
| Mean distance inside the group | 0.053 | 0.050 |
| Median distance to the nearest image of the same group | 0.016 | 0.016 |

- **Copies:** no sign of them. No GAN image is closer to a real photo than the closest pair of real photos.
- **Diversity:** similar to the real defects by these distances. But the images are nearest to only 11 of the 59 real boards.
- **Realism: weak.** A simple classifier separates GAN images from real defects perfectly (AUROC 1.00, 5-fold). The GAN leaves traces, such as a fine grid pattern and blurred metal.
- **Orientation:** all 66 images show the board with the pins down. In the real training photos, 58 of 59 defects have the pins down too. So the GAN repeats this bias of the data and does not repair it.
- **Labels:** the images have no defect type and no mask. In some of them the defect is hard to see.

## Results on the real test photos

Mean and standard deviation over three seeds:

| Arm | Defects found (of 21) | Recall | Good boards rejected (of 201) | F1 | PR-AUC |
|---|---|---|---|---|---|
| G0 | 21, 21, 19 | 0.968 ± 0.055 | 5, 12, 4 | 0.845 ± 0.060 | 0.972 ± 0.013 |
| **G1** | 21, 21, 20 | 0.984 ± 0.027 | **3, 1, 1** | **0.954 ± 0.022** | **0.996 ± 0.000** |
| G2 | 21, 21, 21 | 1.000 ± 0.000 | 10, 3, 3 | 0.891 ± 0.073 | 0.982 ± 0.016 |

Differences, with 95% intervals from drawing the test boards again 10,000 times:

| Difference | PR-AUC | Recall | Share of good boards rejected |
|---|---|---|---|
| G1 - G0 | +0.023 (0.001 to 0.056) | +0.016 (0.000 to 0.048) | -0.027 (-0.045 to -0.012) |
| **G2 - G1** | -0.014 (-0.040 to 0.000) | +0.016 (0.000 to 0.048) | **+0.018 (0.007 to 0.033)** |
| G2 - G0 | +0.010 (-0.018 to 0.041) | +0.032 (0.000 to 0.079) | -0.008 (-0.022 to 0.003) |

The intervals describe the choice of test boards, not the choice of seeds.

- **Ordinary transforms help.** G1 rejects fewer good boards than G0.
- **The GAN does not help beyond that.** G2 finds one more defect in one of three seeds, and rejects more good boards (5.3 against 1.7 on average).
- On validation the three arms are close: PR-AUC 0.937, 0.925 and 0.936.

## By defect type

A board counts as found when at least two of the three seeds find it. 95% Wilson intervals.

| Type | Boards | G0 | G1 | G2 | Mean recall G2 - G1 |
|---|---|---|---|---|---|
| Melt | 11 | 11 (0.74 to 1.00) | 11 (0.74 to 1.00) | 11 (0.74 to 1.00) | +0.03 |
| Bent | 3 | 3 (0.44 to 1.00) | 3 (0.44 to 1.00) | 3 (0.44 to 1.00) | 0 |
| Missing | 3 | 3 (0.44 to 1.00) | 3 (0.44 to 1.00) | 3 (0.44 to 1.00) | 0 |
| Scratch | 3 | 3 (0.44 to 1.00) | 3 (0.44 to 1.00) | 3 (0.44 to 1.00) | 0 |
| Mixed | 1 | 1 (0.21 to 1.00) | 1 (0.21 to 1.00) | 1 (0.21 to 1.00) | 0 |

No defect type improves clearly. The groups are too small to show a small gain.

## Release: gan_v1.0

`models/gan_v1.0` is the G2 model with the best validation PR-AUC (seed 1). On test it finds 21 of 21 defects and rejects 3 of 201 good boards. This is one good seed, so it does not change the verdict.

## Robustness

The attack suite of Phase 3 ran on `gan_v1.0`. At 1/255 (FGSM and PGD) it finds 0 of 21 defects and rejects all 201 good boards, like v1.0. So the GAN does not help against attacks either. See `phase3_attacks/VULNERABILITY_REPORT.md`.

## Limits

- 21 test defects. A gain of one defect cannot be proven.
- The loss balances the classes of each arm. So one defect counts 4.8 times in G2 and 10.2 times in G0 and G1. This is the rule of the recipe, but it is a second difference between G1 and G2.
- One GAN and one set of accepted images. A better GAN could give another answer.
- The test photos were used before by other phases of the project. They did not choose any model or setting here.
- The plan asks for a second human reviewer of the GAN images. The repository has no record of one.
- The final generator is `checkpoints/baseline_dcgan/generator_1000.pt`. With seed 42 it makes the 66 accepted images again (largest difference: 1 of 255 per pixel). The checkpoints of the earlier epochs are only on the `wadood` branch.

## The first comparison

`notebooks/train_gan_comparison.ipynb` and `results/comparison/` hold an earlier comparison: one seed, a different recipe, and no saved training code. It gave the same answer (G1 best, G2 not better), with lower recall for all arms. Use the results of this page.

## Make the results again

```bash
for arm in G0 G1 G2; do for seed in 0 1 2; do python -m GAN.ablation --arm $arm --seed $seed; done; done
python -m GAN.quality_audit
python -m GAN.ablation_results
```

| File | Contents |
|---|---|
| `runs/ablation/` | Settings and history of the nine runs |
| `results/ablation/` | Results per run, per arm, per defect type, the differences and all test scores |
| `results/audit/` | Quality audit |
