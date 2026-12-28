"""U-Net that marks where a defect is (Task 02-G).

It is a separate network from the detector. models/v1.0 still decides whether a board
is defective, and is never changed. This model only draws where the defect is.
Run the checks with: python -m phase1_baseline.localise_model
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from data import IMAGE_SIZE


# The smallest defect in the training split covers 43 pixels at 224 x 224. A board with
# less than about half of that marked in total is treated as having no mark.
SMALLEST_MARK = 20


def to_masks(pixels, threshold):
    """Turn probabilities, a NumPy array [N, height, width], into masks without stray specks."""
    masks = pixels >= threshold
    return masks & (masks.sum(axis=(1, 2), keepdims=True) >= SMALLEST_MARK)


class UpBlock(nn.Module):
    """Double the width and height, add the encoder features of that size, then mix them.

    Group norm is used because half of each training batch is defective, unlike real
    boards. Batch norm would remember that mix and behave differently after training.
    """

    def __init__(self, channels_in, channels_skip, channels_out):
        super().__init__()
        self.mix = nn.Sequential(
            nn.Conv2d(channels_in + channels_skip, channels_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels_out, channels_out, 3, padding=1, bias=False),
            nn.GroupNorm(8, channels_out),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        return self.mix(torch.cat([x, skip], dim=1))


class Decoder(nn.Module):
    """The right-hand side of the U-Net: from 7 x 7 features back to a full-size mask."""

    def __init__(self):
        super().__init__()
        self.up1 = UpBlock(512, 256, 128)  # 14 x 14
        self.up2 = UpBlock(128, 128, 64)   # 28 x 28
        self.up3 = UpBlock(64, 64, 32)     # 56 x 56
        self.up4 = UpBlock(32, 64, 32)     # 112 x 112
        self.up5 = UpBlock(32, 3, 16)      # 224 x 224, with the image itself
        self.last = nn.Conv2d(16, 1, 1)
        # defects are tiny, so start by predicting "no defect" (about 2%) everywhere
        nn.init.constant_(self.last.bias, -4.0)

    def forward(self, image, features):
        half, quarter, eighth, sixteenth, deepest = features
        x = self.up1(deepest, sixteenth)
        x = self.up2(x, eighth)
        x = self.up3(x, quarter)
        x = self.up4(x, half)
        return self.last(self.up5(x, image))


class MaskUNet(nn.Module):
    """U-Net whose left-hand side is a ResNet-18 that starts from ImageNet weights."""

    def __init__(self, pretrained=True):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        # saved weights replace the ImageNet ones, so loading needs no download
        self.encoder = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.encoder.fc = nn.Identity()  # the 1000-class ImageNet layer is not used
        self.decoder = Decoder()

    def train(self, mode=True):
        """The encoder's batch norm keeps its ImageNet averages, as in the frozen layers of Arm C."""
        super().train(mode)
        for layer in self.encoder.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        return self

    def logits(self, x):
        """One value per pixel before the sigmoid, shape [N, 1, 224, 224]."""
        x = (x - self.mean) / self.std
        net = self.encoder
        half = net.relu(net.bn1(net.conv1(x)))
        quarter = net.layer1(net.maxpool(half))
        eighth = net.layer2(quarter)
        sixteenth = net.layer3(eighth)
        return self.decoder(x, (half, quarter, eighth, sixteenth, net.layer4(sixteenth)))

    def forward(self, x):
        """Defect probability of every pixel, shape [N, 1, 224, 224]."""
        return torch.sigmoid(self.logits(x))


if __name__ == "__main__":
    model = MaskUNet().train()
    x = torch.rand(2, 3, IMAGE_SIZE, IMAGE_SIZE)

    # one training step must change every weight, and none of the batch norm averages
    before = {name: value.clone() for name, value in model.state_dict().items()}
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    model.logits(x).mean().backward()
    optimiser.step()
    changed = {name for name, value in model.state_dict().items() if not torch.equal(value, before[name])}
    assert changed == {name for name, _ in model.named_parameters()}

    model.eval()
    with torch.no_grad():
        mask = model(x)
        copy = MaskUNet(pretrained=False).eval()
        copy.load_state_dict(model.state_dict())
        assert torch.equal(copy(x), mask), "a saved copy gives another mask"
    assert mask.shape == (2, 1, IMAGE_SIZE, IMAGE_SIZE) and 0 <= mask.min() and mask.max() <= 1

    specks = np.zeros((2, 10, 10))
    specks[0, 0, :5] = 1    # 5 pixels: a stray speck, removed
    specks[1, :5, :5] = 1   # 25 pixels: kept
    assert to_masks(specks, 0.5).sum(axis=(1, 2)).tolist() == [0, 25]
    print(f"{sum(p.numel() for p in model.parameters()):,} trained parameters")
    print("ALL CHECKS PASSED")
