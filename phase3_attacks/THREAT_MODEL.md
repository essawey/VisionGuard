# Threat model (Task 04-A)

This page fixes what the attacker can do. All results of Phase 3 are valid only inside these limits.

## What is attacked

The defect detector: a photo of a `pcb1` board goes in, a defect score comes out, and a fixed threshold gives the decision.

## Goals of the attacker

| Priority | Goal | Why it matters |
|---|---|---|
| 1 | A defective board looks normal | The defect reaches the customer |
| 2 | A good board looks defective | Good boards are wasted or need a check |

Each photo is attacked toward its wrong answer: defects toward "normal", good boards toward "defect". So recall measures goal 1, and the share of rejected good boards measures goal 2. The two do not influence each other.

## What the attacker knows

| Attacker | Knows | Attacks |
|---|---|---|
| White-box | The weights, the preprocessing and the threshold | FGSM, PGD |
| Transfer | Has a different model for the same task, not the weights of ours | PGD on the other model |
| Score only (held-out set) | Can ask the model for scores many times | Square attack |

The white-box attacker is the worst case. We use it because hiding the weights is not a defense.

## What the attacker can change

- Digital pixels only, after the photo is resized to 224 x 224 and before the model gets it.
- Pixels are in [0, 1]. ImageNet normalisation is inside the model, so the budget is always in real pixel units.
- Main norm: L-infinity. Every pixel can change by at most epsilon = 1, 2, 4 or 8 / 255. The result stays in [0, 1].
- Second norm, only in the held-out set: L2, with a total length of 0.5, 1 or 2.

## What the attacker cannot change

- The weights, the threshold, the REFER band and the training photos.
- The label or the choice of the photo.

## Rules for a fair test

- The attack goes through the full model: normalisation and network. We attack `model.logits(x)`, not the probability, because the gradient of the probability can become 0.
- The threshold is the released one. It is never chosen again on attacked photos.
- Random noise of the same size is the control. It shows if the model is only sensitive to noise.
- Final results use the test split. Development and tuning use validation.
- The held-out attacks must not be used to train or tune a defense.

## Not covered

- Physical attacks: stickers, paint, light, printed patterns.
- Changes to the original large photo before the resize.
- Poisoned training data, stolen models, or attacks on the API and the server.
- Other boards or cameras.

A model that passes these tests is not "secure". It is only harder to fool with these attacks and budgets.
