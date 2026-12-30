"""Automatic part of the quality audit of the 66 accepted GAN images (Task 03-E).

    python -m GAN.quality_audit --data-root data

Three questions, answered with ImageNet features of a ResNet-18 that saw none of these photos:
copies:    is a GAN image closer to a real training defect than real defects are to each other?
diversity: do the GAN images differ from each other as much as real defects do?
realism:   can a simple classifier tell GAN images from real training defects?
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from GAN.ablation import ACCEPTED, load_accepted
from phase1_baseline.models import build_model
from phase3_attacks.common import load_photos

OUT = Path("GAN/results/audit")


def distances(a, b):
    """Cosine distance between every row of a and every row of b."""
    a, b = a / np.linalg.norm(a, axis=1, keepdims=True), b / np.linalg.norm(b, axis=1, keepdims=True)
    return 1 - a @ b.T


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    args = parser.parse_args()
    images, labels, paths = load_photos("train", args.data_root)
    real, names = images[labels == 1], [p for p, y in zip(paths, labels) if y == 1]
    fake = load_accepted()
    model = build_model("b").eval()  # frozen ImageNet backbone
    f_real, f_fake = [model.features((x - model.mean) / model.std).numpy() for x in (real, fake)]

    real_real, fake_real, fake_fake = distances(f_real, f_real), distances(f_fake, f_real), distances(f_fake, f_fake)
    np.fill_diagonal(real_real, np.inf)
    np.fill_diagonal(fake_fake, np.inf)
    nearest_real, nearest_fake = real_real.min(1), fake_real.min(1)
    x, y = np.concatenate([f_real, f_fake]), np.r_[np.zeros(len(f_real)), np.ones(len(f_fake))]
    guess = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=5000)), x, y,
                              cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")[:, 1]
    summary = {
        "accepted_images": len(fake), "real_training_defects": len(real),
        "nearest_real_defect_of_a_real_defect_median": float(np.median(nearest_real)),
        "nearest_real_defect_of_a_gan_image_median": float(np.median(nearest_fake)),
        "gan_images_closer_than_the_closest_real_pair": int((nearest_fake < nearest_real.min()).sum()),
        "different_real_boards_that_are_nearest": len(set(fake_real.argmin(1))),
        "mean_distance_between_real_defects": float(real_real[np.isfinite(real_real)].mean()),
        "mean_distance_between_gan_images": float(fake_fake[np.isfinite(fake_fake)].mean()),
        "nearest_gan_image_of_a_gan_image_median": float(np.median(fake_fake.min(1))),
        "real_or_gan_classifier_auroc": float(roc_auc_score(y, guess)),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    pd.DataFrame({"gan_image": [f.name for f in sorted(ACCEPTED.glob("*.png"))],
                  "nearest_real": [names[i] for i in fake_real.argmin(1)],
                  "distance": nearest_fake}).to_csv(OUT / "nearest_real.csv", index=False)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
