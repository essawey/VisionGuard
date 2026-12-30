"""Classical machine-learning baseline: hand-made features and three simple models.

    python -m phase1_baseline.classical --data-root data

Features of one photo: HOG (the direction of edges) and a colour histogram per region.
Models: logistic regression, SVM with an RBF kernel, random forest (seeds 0, 1 and 2).
The settings and the threshold are chosen on validation. The test split is used once, at the end.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data import PCBDataset
from evaluate import detection_metrics
from phase1_baseline.train import SPLIT_CSV, choose_threshold

OUT = Path("phase1_baseline/results/classical")
HOG = cv2.HOGDescriptor((224, 224), (32, 32), (16, 16), (16, 16), 9)
GRID, BINS, MISS_COST = 4, 8, 10


def features(image):
    """HOG of the grey photo, then an HSV histogram for each cell of a 4 x 4 grid."""
    rgb = (image.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
    parts = [HOG.compute(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)).ravel()]
    hsv, step = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), 224 // GRID
    for r in range(GRID):
        for c in range(GRID):
            cell = hsv[r * step:(r + 1) * step, c * step:(c + 1) * step]
            for channel, top in ((0, 180), (1, 256), (2, 256)):
                parts.append(np.histogram(cell[..., channel], BINS, (0, top))[0] / step**2)
    return np.concatenate(parts)


def load(split, data_root):
    dataset = PCBDataset(SPLIT_CSV, data_root, split)
    items = [dataset[i] for i in range(len(dataset))]
    return np.stack([features(item["image"]) for item in items]), np.array([int(item["label"]) for item in items])


def candidates():
    """Name, settings and a function that builds the model for one seed."""
    for c in (0.001, 0.01, 0.1, 1):
        yield "logistic regression", {"C": c}, lambda seed, c=c: make_pipeline(
            StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=5000, random_state=seed))
    for c in (1, 10, 100):
        for parts in (50, 200):
            yield "SVM (RBF)", {"C": c, "pca": parts}, lambda seed, c=c, parts=parts: make_pipeline(
                StandardScaler(), PCA(parts, random_state=seed),
                SVC(C=c, class_weight="balanced", probability=True, random_state=seed))
    for leaf in (1, 3):
        yield "random forest", {"min_samples_leaf": leaf}, lambda seed, leaf=leaf: RandomForestClassifier(
            500, min_samples_leaf=leaf, class_weight="balanced", n_jobs=4, random_state=seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    args = parser.parse_args()
    (x_train, y_train), (x_val, y_val), (x_test, y_test) = [load(s, args.data_root) for s in ("train", "val", "test")]

    tuning = []
    for name, settings, build in candidates():
        score = average_precision_score(y_val, build(0).fit(x_train, y_train).predict_proba(x_val)[:, 1])
        tuning.append({"model": name, "settings": json.dumps(settings), "val_pr_auc": score, "build": build})
    tuning = pd.DataFrame(tuning)
    chosen = tuning.loc[tuning.groupby("model", sort=False)["val_pr_auc"].idxmax()]

    rows = []
    for _, pick in chosen.iterrows():
        for seed in ((0,) if pick["model"] == "logistic regression" else (0, 1, 2)):  # logistic regression has no random part
            model = pick["build"](seed).fit(x_train, y_train)
            val, test = (model.predict_proba(x)[:, 1] for x in (x_val, x_test))
            rows.append({"model": pick["model"], "settings": pick["settings"], "seed": seed,
                         "val_pr_auc": average_precision_score(y_val, val),
                         **detection_metrics(y_test, test, choose_threshold(y_val, val, MISS_COST))})
    OUT.mkdir(parents=True, exist_ok=True)
    tuning.drop(columns="build").to_csv(OUT / "tuning_val.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "test.csv", index=False)
    print(f"{x_train.shape[1]} features")
    print(tuning.drop(columns="build").round(3).to_string(index=False))
    print(pd.DataFrame(rows)[["model", "seed", "val_pr_auc", "tp", "fn", "fp", "auroc", "pr_auc"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
