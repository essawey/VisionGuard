"""Load the frozen pcb1 split as PyTorch batches.

Images are RGB floats in [0, 1]. ImageNet normalisation belongs inside the model.
Run the checks with: python data.py DATA_ROOT SPLIT_CSV
"""
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as F

IMAGE_SIZE = 224
BATCH_SIZE = 32
SEEDS = (0, 1, 2)


def set_seed(seed):
    """Make random choices repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds every GPU


class PCBDataset(Dataset):
    def __init__(self, csv_path, data_root, split, image_size=IMAGE_SIZE, augment=False):
        if split not in ("train", "val", "test"):
            raise ValueError(f"unknown split: {split}")
        table = pd.read_csv(csv_path)
        self.rows = table[table["split"] == split].reset_index(drop=True)
        self.root = Path(data_root)
        self.size = [image_size, image_size]
        self.augment = augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows.iloc[i]

        with Image.open(self.root / row["image"]) as im:
            image = F.to_tensor(F.resize(im.convert("RGB"), self.size))

        if pd.isna(row["mask"]):  # normal images have no mask file
            mask = torch.zeros(1, *self.size)
        else:
            with Image.open(self.root / row["mask"]) as m:
                m = F.resize(m, self.size, interpolation=InterpolationMode.NEAREST)
                # mask pixels are class numbers, so anything above 0 is a defect
                mask = torch.from_numpy(np.array(m) > 0).float().unsqueeze(0)

        if self.augment:
            # flips must change the image and the mask together
            if torch.rand(1) < 0.5:
                image, mask = F.hflip(image), F.hflip(mask)
            if torch.rand(1) < 0.5:
                image, mask = F.vflip(image), F.vflip(mask)
            brightness = 0.9 + 0.2 * torch.rand(1).item()  # 0.9 to 1.1
            image = (image * brightness).clamp(0, 1)

        return {
            "image": image,
            "label": torch.tensor(float(row["label"])),
            "mask": mask,
            "path": row["image"],
        }


def get_loader(split, csv_path="splits/pcb1.csv", data_root="data", seed=0,
               batch_size=BATCH_SIZE, image_size=IMAGE_SIZE, num_workers=2):
    """Only the training split is shuffled and augmented."""
    train = split == "train"
    dataset = PCBDataset(csv_path, data_root, split, image_size, augment=train)
    return DataLoader(dataset, batch_size=batch_size, shuffle=train,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available(),
                      generator=torch.Generator().manual_seed(seed))


if __name__ == "__main__":
    data_root, csv_path = sys.argv[1], sys.argv[2]

    for split, expected in (("train", 661), ("val", 221), ("test", 222)):
        n = len(PCBDataset(csv_path, data_root, split))
        assert n == expected, f"{split}: {n}, expected {expected}"
        print(f"{split}: {n} images")

    batch = next(iter(get_loader("train", csv_path, data_root)))
    print("image batch:", tuple(batch["image"].shape), "mask batch:", tuple(batch["mask"].shape))
    low, high = batch["image"].min().item(), batch["image"].max().item()
    assert 0 <= low and high <= 1
    print(f"pixel range: {low:.3f} to {high:.3f}")

    val = PCBDataset(csv_path, data_root, "val")
    normal = val[int(val.rows.index[val.rows["label"] == 0][0])]
    defect = val[int(val.rows.index[val.rows["label"] == 1][0])]
    assert normal["mask"].sum() == 0 and defect["mask"].sum() > 0
    print("defect mask pixels:", int(defect["mask"].sum()))

    # red marks the labelled defect
    overlay = defect["image"].clone()
    overlay[0] = torch.maximum(overlay[0], defect["mask"][0])
    F.to_pil_image(torch.cat([defect["image"], overlay], dim=2)).save("data_check.png")
    print("saved data_check.png\nALL CHECKS PASSED")
