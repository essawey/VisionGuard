"""The two models of this phase (Task 04-B).

target:    ResNet-18 with the reference recipe of CONTRACT.md
surrogate: a small CNN. It is the "other model" of the transfer attacker
"""
import torch
from torch import nn


class SmallCNN(nn.Module):
    """Four convolution blocks, trained from random weights."""

    def __init__(self):
        super().__init__()
        layers, channels = [], 3
        for out in (16, 32, 64, 128):
            layers += [nn.Conv2d(channels, out, 3, padding=1, bias=False), nn.BatchNorm2d(out),
                       nn.ReLU(), nn.MaxPool2d(2)]
            channels = out
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(2 * channels, 1)

    def logits(self, x):
        x = self.features((x - 0.5) / 0.25)
        return self.head(torch.cat([x.mean((2, 3)), x.amax((2, 3))], dim=1)).squeeze(1)

    def forward(self, x):
        return torch.sigmoid(self.logits(x))


def build(name):
    if name == "surrogate":
        return SmallCNN()
    if name == "target":
        import phase3_attacks.common  # noqa: F401, makes the team code available
        from phase1_baseline.models import build_model
        return build_model("c")  # the reference ResNet-18: layer4 and the last layer are trained
    raise ValueError(f"unknown model: {name}")
