"""Phase 1 detectors. Every model follows CONTRACT.md.

Arm A: a small CNN trained from scratch.
Arm B: a pretrained ResNet-18 that stays frozen; only a new final layer trains.
Arm C: the same ResNet-18, but its last block (layer4) trains too.
Run the checks with: python -m phase1_baseline.models
"""
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from data import IMAGE_SIZE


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


class FrozenResNet18(Detector):
    """Arm B: ResNet-18 as a fixed feature extractor. Only the head trains."""

    def __init__(self):
        # the pretrained weights expect the ImageNet normalisation
        super().__init__(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        self.backbone.fc = nn.Identity()  # remove the 1000-class ImageNet layer
        self.backbone.requires_grad_(False)
        self.head = nn.Linear(512, 1)

    def train(self, mode=True):
        """Keep the backbone in eval mode.

        Without this, its batch norm would update its running averages from our
        images, so the backbone would change even though its weights are frozen.
        """
        super().train(mode)
        self.backbone.eval()
        return self

    def features(self, x):
        # no torch.no_grad() here: the attacks need the gradient of the image
        return self.backbone(x)  # [N, 512], averaged over the whole board


class FineTunedResNet18(FrozenResNet18):
    """Arm C: Arm B, but the last block of the backbone (layer4) trains too.

    The early layers find edges and textures, which are useful for any image.
    layer4 is the most specific to ImageNet objects, so it is the part to adapt.
    """

    def __init__(self):
        super().__init__()
        self.backbone.layer4.requires_grad_(True)

    def train(self, mode=True):
        """Only layer4 follows the mode. The frozen layers stay in eval mode."""
        super().train(mode)
        self.backbone.layer4.train(mode)
        return self


ARMS = {"a": CustomCNN, "b": FrozenResNet18, "c": FineTunedResNet18}


def build_model(arm):
    return ARMS[arm]()


if __name__ == "__main__":
    for arm in ARMS:
        model = build_model(arm).eval()
        x = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE, requires_grad=True)
        score = model(x)
        assert score.shape == (2,) and 0 <= score.min() and score.max() <= 1
        assert torch.allclose(score, torch.sigmoid(model.logits(x)))
        score.sum().backward()
        assert x.grad.abs().sum() > 0, "no gradient reaches the image"

        # one training step must change the trained parts and nothing else
        before = {name: value.clone() for name, value in model.state_dict().items()}
        trained = {name for name, p in model.named_parameters() if p.requires_grad}
        optimiser = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-3)
        model.train()
        model.logits(x.detach()).sum().backward()
        optimiser.step()
        changed = {name for name, value in model.state_dict().items()
                   if not torch.equal(value, before[name])}
        assert trained <= changed, "a trained layer did not change"
        if arm == "b":
            assert changed == {"head.weight", "head.bias"}, "the frozen backbone changed"
        if arm == "c":
            assert all(name.startswith(("backbone.layer4.", "head.")) for name in changed), \
                "a frozen layer changed"

        total = sum(p.numel() for p in model.parameters())
        print(f"arm {arm}: {total:,} parameters, "
              f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,} trained")
    print("ALL CHECKS PASSED")
