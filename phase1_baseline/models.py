"""Phase 1 detectors. Every model follows CONTRACT.md.

Arm A: a small CNN trained from scratch. Arms B and C (ResNet-18) come later.
Run the checks with: python -m phase1_baseline.models
"""
import torch
from torch import nn


class Detector(nn.Module):
    """The parts of the contract that every arm shares.

    An arm only has to define features(x), which returns one row of numbers
    per image, and head, which turns that row into one value.
    """

    def __init__(self, mean, std):
        super().__init__()
        # buffers are saved with the weights and move to the GPU, but are not trained
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def logits(self, x):
        """Value before the sigmoid, shape [N]. Use it with BCEWithLogitsLoss."""
        return self.head(self.features((x - self.mean) / self.std)).squeeze(1)

    def forward(self, x):
        """Probability of a defect, shape [N]."""
        return torch.sigmoid(self.logits(x))


def conv_block(channels_in, channels_out):
    """Two convolutions, then halve the width and height."""
    return nn.Sequential(
        nn.Conv2d(channels_in, channels_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(inplace=True),
        nn.Conv2d(channels_out, channels_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(channels_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class CustomCNN(Detector):
    """Arm A: five convolution blocks with random starting weights."""

    def __init__(self, channels=(16, 32, 64, 128, 256), dropout=0.3):
        super().__init__(mean=[0.5, 0.5, 0.5], std=[0.25, 0.25, 0.25])
        sizes = (3, *channels)
        self.blocks = nn.Sequential(*[conv_block(a, b) for a, b in zip(sizes, sizes[1:])])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * channels[-1], 1))

    def features(self, x):
        x = self.blocks(x)  # [N, 256, 7, 7] for a 224 x 224 image
        # the average describes the whole board, the maximum keeps a small defect visible
        return torch.cat([x.mean(dim=(2, 3)), x.amax(dim=(2, 3))], dim=1)


ARMS = {"a": CustomCNN}


def build_model(arm):
    return ARMS[arm]()


if __name__ == "__main__":
    for arm in ARMS:
        model = build_model(arm).eval()
        x = torch.rand(2, 3, 224, 224, requires_grad=True)
        score = model(x)
        assert score.shape == (2,) and 0 <= score.min() and score.max() <= 1
        assert torch.allclose(score, torch.sigmoid(model.logits(x)))
        score.sum().backward()
        assert x.grad.abs().sum() > 0, "no gradient reaches the image"
        print(f"arm {arm}: {sum(p.numel() for p in model.parameters()):,} parameters")
    print("ALL CHECKS PASSED")
