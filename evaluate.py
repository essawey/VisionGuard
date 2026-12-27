"""Shared metrics, so every VisionGuard model is graded the same way.

A score is the model's probability of a defect, from 0 to 1.
Label 1 = defect, 0 = normal. Choose the threshold on validation, never on test.
Run the checks with: python evaluate.py
"""
import time

import numpy as np
import torch
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)


def detection_metrics(labels, scores, threshold):
    """Image-level metrics. A score at or above the threshold means defect."""
    labels = np.asarray(labels).astype(int)
    scores = np.asarray(scores, dtype=float)
    if set(labels.tolist()) != {0, 1}:
        raise ValueError("labels must contain both normal (0) and defect (1) images")
    if not (np.isfinite(scores).all() and scores.min() >= 0 and scores.max() <= 1):
        raise ValueError("scores must be probabilities from 0 to 1")

    predictions = (scores >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel().tolist()
    return {
        "threshold": float(threshold),
        "recall": float(recall_score(labels, predictions)),
        "false_accept_rate": fn / (fn + tp),  # defects passed as good
        "false_reject_rate": fp / (fp + tn),  # good boards rejected
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        # these two judge the ranking of the scores, so they ignore the threshold
        "auroc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def mask_metrics(pred, true):
    """Dice and IoU for two 0/1 masks. Two empty masks agree, so they score 1."""
    pred, true = np.asarray(pred).astype(bool), np.asarray(true).astype(bool)
    if pred.shape != true.shape:
        raise ValueError(f"mask shapes differ: {pred.shape} and {true.shape}")
    overlap = np.logical_and(pred, true).sum()
    total = pred.sum() + true.sum()
    if total == 0:
        return {"dice": 1.0, "iou": 1.0}
    return {"dice": float(2 * overlap / total), "iou": float(overlap / (total - overlap))}


@torch.no_grad()
def predict(model, loader, device):
    """Return the labels and scores for every image in the loader."""
    model.to(device).eval()
    labels, scores = [], []
    for batch in loader:
        output = model(batch["image"].to(device)).reshape(-1)
        if len(output) != len(batch["label"]):
            raise ValueError("the model must return one score per image")
        scores.append(output.float().cpu())
        labels.append(batch["label"])
    return torch.cat(labels).numpy(), torch.cat(scores).numpy()


@torch.no_grad()
def speed_and_memory(model, image, device, warmup=10, runs=50):
    """Median time for one image, and peak GPU memory (None on a CPU)."""
    model.to(device).eval()
    image = image.to(device)
    on_gpu = torch.device(device).type == "cuda"
    if on_gpu:
        torch.cuda.reset_peak_memory_stats(device)

    times = []
    for i in range(warmup + runs):
        if on_gpu:
            torch.cuda.synchronize(device)  # GPU work runs in the background, so wait for it
        start = time.perf_counter()
        model(image)
        if on_gpu:
            torch.cuda.synchronize(device)
        if i >= warmup:  # the first runs are slower than normal
            times.append((time.perf_counter() - start) * 1000)

    memory = torch.cuda.max_memory_allocated(device) / 1024**2 if on_gpu else None
    return {"latency_ms": float(np.median(times)), "peak_gpu_memory_mb": memory}


def evaluate_model(model, loader, threshold, device="cuda"):
    """Grade a model whose output is one defect probability per image."""
    labels, scores = predict(model, loader, device)
    results = detection_metrics(labels, scores, threshold)
    one_image = loader.dataset[0]["image"].unsqueeze(0)
    results.update(speed_and_memory(model, one_image, device))
    return results


if __name__ == "__main__":
    # small example with answers worked out by hand
    results = detection_metrics([0, 0, 0, 0, 1, 1], [0.1, 0.2, 0.6, 0.3, 0.9, 0.4], 0.5)
    expected = {"recall": 0.5, "false_accept_rate": 0.5, "false_reject_rate": 0.25,
                "precision": 0.5, "f1": 0.5, "balanced_accuracy": 0.625,
                "auroc": 0.875, "pr_auc": 5 / 6, "tn": 3, "fp": 1, "fn": 1, "tp": 1}
    for name, value in expected.items():
        assert abs(results[name] - value) < 1e-9, f"{name}: {results[name]}, expected {value}"
        print(f"{name}: {results[name]:.3f}")

    masks = mask_metrics([1, 1, 0, 0], [1, 0, 0, 0])
    assert abs(masks["dice"] - 2 / 3) < 1e-9 and abs(masks["iou"] - 0.5) < 1e-9
    print(f"dice: {masks['dice']:.3f}  iou: {masks['iou']:.3f}")

    # a tiny model that scores an image by its brightness
    class Brightness(torch.nn.Module):
        def forward(self, x):
            return x.mean(dim=(1, 2, 3))

    data = [{"image": torch.full((3, 224, 224), s), "label": torch.tensor(y)}
            for s, y in [(0.1, 0.0), (0.2, 0.0), (0.7, 1.0), (0.9, 1.0)]]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    results = evaluate_model(Brightness(), torch.utils.data.DataLoader(data, batch_size=3), 0.5, device)
    assert results["recall"] == 1 and results["auroc"] == 1 and results["fp"] == 0
    print(f"model test on {device}: {results['latency_ms']:.3f} ms per image, "
          f"GPU memory: {results['peak_gpu_memory_mb']}")
    print("ALL CHECKS PASSED")
