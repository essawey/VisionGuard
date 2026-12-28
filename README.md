# VisionGuard-AI

Finding defects on circuit boards (PCB), and keeping the model working under adversarial attacks.

## Phase 4: Defense and robust retraining (Aya)

I trained a ResNet-18 that still finds most of the defects when the image is attacked. The final model is **v2.0**.

### Where to find things

| Path | What it is |
|---|---|
| `models/v2.0/model.pt` | The final model |
| `models/v2.0/visionguard_model.py` | Code to load the model and get a decision |
| `models/v2.0/config.json` | Thresholds, temperature and image size |
| `models/v2.0/metrics.json` | Clean test results |
| `models/v2.0/MODEL_CARD.md` | All the test results and the known problems |
| `phase4_defense/phase4_defense.ipynb` | The full notebook with the outputs |

### How to use the model

Install `torch`, `torchvision`, `numpy` and `pillow`. Run this from the main folder of the repo:

```python
import sys
sys.path.append("models/v2.0")

import numpy as np
import torch
from PIL import Image
from visionguard_model import load_model, decide

model, config = load_model("models/v2.0", device="cpu")   # or "cuda"

image = Image.open("board.jpg").convert("RGB").resize((224, 224), Image.BILINEAR)
x = torch.from_numpy(np.array(image)).permute(2, 0, 1).float().unsqueeze(0) / 255

with torch.no_grad():
    score = model(x)[0].item()      # probability of a defect
print(score, decide(score, config))   # PASS, REFER or FAIL
```

- **PASS**: the board is good.
- **FAIL**: the board has a defect.
- **REFER**: the model is not sure, so a person checks the board.

Do not normalize the image. The model does it inside.

### Main results

Test set: 222 images (21 with defects, 201 good).

| Model | Test | Defects found (recall) | Good boards rejected (FRR) |
|---|---|---|---|
| Baseline (no defense) | clean | 1.00 | 0.03 |
| Baseline (no defense) | PGD attack, 4/255 | 0.00 | 1.00 |
| **v2.0** | clean | 0.90 | 0.03 |
| **v2.0** | PGD attack, 4/255 | 0.71 | 0.15 |

These numbers use one threshold, without the REFER option. The baseline here is the one I trained in my notebook, not the team model v1.0.

### Notes for the team

- **Evaluation (Toqa):** attack `model.logits(x)`, or `model.raw_logits(x)` if the library needs two outputs. Do not attack the probability.
- **Product (Mohamed):** use the example above, with the same resize, and show the three decisions.
- **Data:** VisA pcb1, 661 train, 221 validation and 222 test images. Please use the same split when you compare models with v2.0.

### Known problems

- The test set has only 21 defects, so the results can change with more data.
- In very bright images the model rejects most of the good boards. In dark images it misses more defects.
- It was tested on one board type only, with digital attacks only.
