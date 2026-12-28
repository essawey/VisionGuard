# Robust model v2.0 (Phase 4, Aya)

```python
from visionguard_model import load_model, decide

model, config = load_model("models/v2.0", device="cpu")   # or "cuda"
score = model(x)[0].item()          # x: (1, 3, 224, 224), RGB, values 0 to 1
print(decide(score, config))        # PASS, REFER or FAIL
```

- Resize with PIL bilinear to 224x224 and divide by 255. The normalization is inside the model.
- For attacks use `model.logits(x)`, or `model.raw_logits(x)` if the library needs two outputs. Do not attack the probability.
- Results and known problems: see `MODEL_CARD.md`.
