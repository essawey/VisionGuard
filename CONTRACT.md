# Model contract

Every VisionGuard model follows these rules, so any model can be graded, attacked or put in the product without changing other code.

Status: proposed. Changes need the team's agreement.

## Input and output

`score = model(x)`

| | Rule |
|---|---|
| `x` | Float tensor, shape `[N, 3, 224, 224]`, RGB, pixels in [0, 1] |
| `score` | Float tensor, shape `[N]`, probability of a defect from 0 to 1 |
| Labels | 1 = defect, 0 = normal |
| Decision | `score >= threshold` means defect |

- Preprocessing, such as ImageNet normalisation, happens inside the model.
- The final sigmoid also happens inside the model.
- Gradients must flow from `score` back to `x`, because the attacks need them. Do not use `no_grad` or `detach` in `forward`.
- For training, a model also has `model.logits(x)`, the value before the sigmoid. Use it with `BCEWithLogitsLoss`.

## Data

- Everyone uses `splits/pcb1.csv` and `data.py`. The split is frozen.
- Train on `train`, choose settings and the threshold on `val`, and use `test` only for final results.
- Synthetic or attacked images never replace the real validation and test images.

## Results

- Everyone uses `evaluate.py`.
- False-accept rate means defects passed as good, so it equals 1 - recall.
- Report the mean and standard deviation over seeds 0, 1 and 2.
- State the hardware used for speed results.

## Saved models

Each released model has its own folder, such as `models/v1.0/`:

| File | Contents |
|---|---|
| `model.pt` | Weights only: `torch.save(model.state_dict(), path)` |
| `config.json` | Version, model name, image size, threshold, seed |
| `metrics.json` | Output of `evaluate.py` on `test` |

A released model is never changed. An improved model gets a new version.

## Reference training recipe

For teammates who need their own detector before v1.0 is ready.

| Setting | Value |
|---|---|
| Model | ResNet-18 with ImageNet weights |
| Trained layers | `layer4` and a new one-output final layer; the rest is frozen, with its batch norm in eval mode |
| Loss | `BCEWithLogitsLoss`, `pos_weight` = normal / defect images in `train` (602 / 59) |
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-4 |
| Batch size | 32 |
| Epochs | 20, keeping the epoch with the best validation PR-AUC |
| Augmentation | The one in `data.py` |
| Seeds | 0, 1, 2 |
