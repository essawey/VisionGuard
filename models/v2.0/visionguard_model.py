import json
import os
import torch
import torch.nn as nn
from torchvision.models import resnet18


class VisionGuardModel(nn.Module):
    # score = model(x)
    # x: RGB images, shape (N, 3, 224, 224), values from 0 to 1. Score: probability of a defect, shape (N,)

    def __init__(self, temperature=1.0):
        super().__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, 2)
        self.register_buffer("mean", torch.zeros(1, 3, 1, 1))   # the real values come from model.pt
        self.register_buffer("std", torch.ones(1, 3, 1, 1))
        self.temperature = temperature

    def raw_logits(self, x):
        # Two outputs (normal, defect), the same as in my notebook. Libraries like torchattacks need this form.
        if x.ndim != 4 or tuple(x.shape[1:]) != (3, 224, 224):
            raise ValueError("expected shape (N, 3, 224, 224)")
        if not torch.is_floating_point(x) or not torch.isfinite(x).all():
            raise ValueError("expected float values without NaN")
        if x.min() < -1e-4 or x.max() > 1 + 1e-4:
            raise ValueError("expected pixels between 0 and 1")
        return self.backbone((x - self.mean) / self.std)

    def logits(self, x):
        # One value per image, before the sigmoid (team contract).
        normal, defect = self.raw_logits(x).unbind(dim=1)
        return (defect - normal) / self.temperature

    def forward(self, x):
        return torch.sigmoid(self.logits(x))


def decide(score, config):
    if score < config["refer_low"]:
        return "PASS"
    if score >= config["refer_high"]:
        return "FAIL"
    return "REFER"


def load_model(folder, device="cpu"):
    with open(os.path.join(folder, "config.json")) as f:
        config = json.load(f)
    model = VisionGuardModel(config["temperature"])
    model.load_state_dict(torch.load(os.path.join(folder, "model.pt"), map_location="cpu"))
    return model.to(device).eval(), config
