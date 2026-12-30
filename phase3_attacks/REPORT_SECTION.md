# Phase 3: Adversarial attack evaluation

## Aim

Phase 3 asks how easily the defect detector can be fooled on purpose, and tests the defended model independently of the person who built it.

## Threat model

The attacker changes the digital 224 x 224 photo before the model sees it. The main goal is to make a defective board look normal. The second goal is to make a good board look defective. Pixels are in [0, 1], and normalisation is part of the attacked model. The main budget is the L-infinity norm with epsilon = 1, 2, 4 and 8 / 255. We study an attacker who knows the weights, one who only has a different model (transfer), and one who only sees the score. Physical attacks are outside the scope.

## Method

FGSM takes one step in the direction of the gradient sign:

x_adv = clip(x + epsilon * sign(grad_x L(theta, x, y)), 0, 1)

PGD repeats smaller steps, 10 in the standard suite, from a random start, and returns to the budget after each step. For our models with one output, we use the logit, moved toward the wrong class, as the loss L. It has the same gradient sign as the cross-entropy, but its gradient does not become zero when the model is very sure.

One command runs the suite on any model that follows the team contract. Random noise of the same size is the control. The threshold always stays the released one. For the transfer attack we trained our own ResNet-18 and a small CNN on the training split. A held-out set was not used in Phase 4: PGD with 100 steps and 5 starts, PGD with the L2 norm, the gradient-free Square attack, and PGD saved as an 8-bit picture.

All results use the 222 test photos: 21 defective and 201 good.

## Results

| Model | Photos | Defects found | Good boards rejected |
|---|---|---|---|
| v1.0 | Clean | 20 of 21 | 2 of 201 |
| v1.0 | FGSM or PGD, 1/255 | 0 of 21 | 201 of 201 |
| gan_v1.0 | Clean | 21 of 21 | 3 of 201 |
| gan_v1.0 | FGSM or PGD, 1/255 | 0 of 21 | 201 of 201 |
| v2.0 | Clean | 19 of 21 | 7 of 201 |
| v2.0 | PGD, 1/255 | 17 of 21 | 8 of 201 |
| v2.0 | PGD, 2/255 | 17 of 21 | 14 of 201 |
| v2.0 | PGD, 4/255 | 15 of 21 | 30 of 201 |
| v2.0 | PGD, 8/255 | 9 of 21 | 57 of 201 |
| v2.0 | Held-out PGD, 100 steps, 5 starts, 4/255 | 15 of 21 | 30 of 201 |
| v2.0 | Held-out L2, length 1.0 | 15 of 21 | 24 of 201 |
| v2.0 | Held-out Square attack, 4/255 | 17 of 21 | 10 of 201 |

![Robustness curves](figures/robustness_curves.png)

**The baseline fails completely at the smallest budget**, although random noise at 8/255 costs it only one more defect. It also fails when the attacker does not know its weights: attacked photos made on our own ResNet-18 at 4/255 make it miss all 21 defects. The small CNN is a weaker source (3 missed defects at 4/255 and 6 at 8/255).

**The GAN model fails in the same way** as the baseline, at the smallest budget. Synthetic defects do not help against attacks.

**The defended model is clearly harder to fool.** Stronger PGD does not lower its result, and the gradient-free attack is weaker than PGD, so we see no sign of a hidden gradient. None of the transfer attacks changed its number of found defects.

**The defended model still has a weakness.** At 4/255 it rejects 30 of the 43 good boards with the pins down and none of the 158 with the pins up. This follows the photo bias of the data set, where most defective boards have the pins down.

## Discussion

High accuracy on clean photos says nothing about attacks: v1.0 has an AUROC of 0.999 on clean photos and 0.000 at 1/255. Adversarial training costs one more missed defect and five more rejected good boards on clean photos, and gives large gains under attack. The REFER band is useful for unsure clean photos, but it is not a defense, because an attack moves the score past it.

## Limits

The test set has only 21 defects, so the intervals are wide: the recall of v2.0 at 4/255 is 0.71, with a 95% interval from 0.50 to 0.86. We tested one board type and one seed per released model, with digital attacks only. These results do not show that v2.0 is secure. They show that it is harder to fool within the tested budgets.
