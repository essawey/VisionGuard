"""Final comparison of Arms A, B and C on the test split, and export of v1.0.

Usage, from the repository folder:
    python -m phase1_baseline.final_test --runs RUNS --data-root DATA --check
    python -m phase1_baseline.final_test --runs RUNS --data-root DATA

With --check, only validation images are used. It confirms that every saved model
still gives the validation scores from its training run.

Without --check, the same check runs first and then the test split is used, once.
Nothing is chosen here: v1.0 is Arm C seed 0, and each run keeps the threshold
that was chosen on validation and saved in its metrics.json.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from data import BATCH_SIZE, IMAGE_SIZE, SEEDS, get_loader
from evaluate import detection_metrics, predict, speed_and_memory
from phase1_baseline.models import ARMS, build_model
from phase1_baseline.release import load_release, save_release
from phase1_baseline.train import SPLIT_CSV, git_commit

VERSION, RELEASE_ARM, RELEASE_SEED = "v1.0", "c", 0
MISS_COST = 10  # see phase1_baseline/threshold_note.md
TOLERANCE = 1e-3  # allowed difference between two computations of the same score

DETECTION = ["recall", "false_accept_rate", "false_reject_rate", "precision", "f1",
             "balanced_accuracy", "auroc", "pr_auc"]
SPEED = ["latency_ms", "images_per_second", "peak_gpu_memory_mb"]
TRAINING = ["training_seconds", "parameters", "trained_parameters", "peak_training_memory_mb"]


def read_runs(folder):
    """The metrics.json of all nine runs, after checking that they can be compared."""
    runs = []
    for arm in ARMS:
        for seed in SEEDS:
            path = Path(folder) / f"arm_{arm}" / f"seed{seed}"
            for name in ("model.pt", "metrics.json", "val_scores.csv"):
                if not (path / name).exists():
                    raise SystemExit(f"missing file: {path / name}")
            run = json.loads((path / "metrics.json").read_text())
            settings = run["settings"]
            if (run["arm"], run["seed"], run["split"]) != (arm, seed, "val"):
                raise SystemExit(f"{path} holds another run")
            if (settings["image_size"], settings["miss_cost"]) != (IMAGE_SIZE, MISS_COST):
                raise SystemExit(f"{path} used image size {settings['image_size']} and miss cost "
                                 f"{settings['miss_cost']}, expected {IMAGE_SIZE} and {MISS_COST}")
            runs.append({**run, "folder": path})
    return runs


def load_run(run):
    model = build_model(run["arm"])
    model.load_state_dict(torch.load(run["folder"] / "model.pt", map_location="cpu", weights_only=True))
    return model


def check_validation(model, saved_csv, loader, device):
    """Stop unless the model gives the validation scores saved after training."""
    saved = pd.read_csv(saved_csv)
    if saved["image"].tolist() != loader.dataset.rows["image"].tolist():
        raise SystemExit(f"{saved_csv} was made with another split")
    _, scores = predict(model, loader, device)
    difference = float(np.abs(scores - saved["score"].to_numpy()).max())
    if not difference <= TOLERANCE:
        raise SystemExit(f"{saved_csv}: scores differ by up to {difference:.4f}, so stop here")
    return difference


@torch.no_grad()
def images_per_second(model, images, device, warmup=3, runs=20):
    """Speed when the images arrive in full batches."""
    images, times = images.to(device), []
    for i in range(warmup + runs):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model(images)
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            times.append(time.perf_counter() - start)
    return len(images) / float(np.median(times))


def comparison_table(results):
    """One column per arm, mean ± standard deviation over the seeds."""
    names = DETECTION + SPEED + TRAINING
    columns = {}
    for arm, group in pd.DataFrame(results).groupby("arm"):
        numbers = group[names].astype(float)
        columns[f"arm {arm}"] = [f"{m:,.3f} ± {s:,.3f}" for m, s in zip(numbers.mean(), numbers.std())]
    return pd.DataFrame(columns, index=names)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", required=True, help="folder that holds arm_a, arm_b and arm_c")
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--results", default="phase1_baseline/results")
    parser.add_argument("--release", default=f"models/{VERSION}")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--check", action="store_true", help="validation only, test is not used")
    args = parser.parse_args()

    results_folder, release = Path(args.results), Path(args.release)
    for folder in (results_folder, release):
        if folder.exists() and not args.check:
            raise SystemExit(f"{folder} already exists. The final test is run only once.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no GPU found. Turn on the GPU in the notebook settings.")
    hardware = torch.cuda.get_device_name() if args.device == "cuda" else "CPU"

    runs = read_runs(args.runs)
    print(f"found all {len(runs)} runs, using {hardware}")
    val_loader = get_loader("val", SPLIT_CSV, args.data_root)
    for run in runs:
        difference = check_validation(load_run(run), run["folder"] / "val_scores.csv",
                                      val_loader, args.device)
        print(f"arm {run['arm']} seed {run['seed']}: same validation scores "
              f"(largest difference {difference:.1e})", flush=True)
    if args.check:
        print("ALL CHECKS PASSED. The test split was not used.")
        return

    print("\nrunning the final test ...", flush=True)
    test_loader = get_loader("test", SPLIT_CSV, args.data_root)
    batch = next(iter(test_loader))["image"]
    assert len(batch) == BATCH_SIZE
    results, scores_table = [], test_loader.dataset.rows[["image", "label"]].copy()
    for run in runs:
        model = load_run(run)
        labels, scores = predict(model, test_loader, args.device)
        scores_table[f"arm_{run['arm']}_seed{run['seed']}"] = scores
        results.append({
            "arm": run["arm"], "seed": run["seed"], "split": "test",
            **detection_metrics(labels, scores, run["threshold"]),
            **speed_and_memory(model, batch[:1], args.device),
            "images_per_second": images_per_second(model, batch, args.device),
            **{name: run[name] for name in TRAINING},
            "hardware": hardware, "torch": torch.__version__, "commit": git_commit(),
        })

    # saved before anything is printed, so a crash cannot lead to a second look at test
    results_folder.mkdir(parents=True)
    pd.DataFrame(results).to_csv(results_folder / "test_runs.csv", index=False)
    scores_table.to_csv(results_folder / "test_scores.csv", index=False)
    table = comparison_table(results)
    table.to_csv(results_folder / "test_comparison.csv", encoding="utf-8-sig")

    chosen = next(i for i, run in enumerate(runs)
                  if (run["arm"], run["seed"]) == (RELEASE_ARM, RELEASE_SEED))
    run, model = runs[chosen], build_model(RELEASE_ARM)
    save_release(release, run["folder"] / "model.pt", {
        "version": VERSION, "model": type(model).__name__, "arm": run["arm"], "seed": run["seed"],
        "image_size": IMAGE_SIZE, "threshold": run["threshold"],
        "threshold_rule": f"lowest cost on validation, one missed defect = {MISS_COST} false rejects",
        "preprocessing": {"colour": "RGB", "pixel_range": [0, 1],
                          "resize": "torchvision resize in data.py",
                          "normalisation": "inside the model",
                          "mean": [round(v, 3) for v in model.mean.flatten().tolist()],
                          "std": [round(v, 3) for v in model.std.flatten().tolist()]},
        "split": SPLIT_CSV, "best_epoch": run["best_epoch"], "training": run["settings"],
        "training_commit": run["commit"],
    }, results[chosen])
    released, _ = load_release(release)
    check_validation(released, run["folder"] / "val_scores.csv", val_loader, args.device)

    frame = pd.DataFrame(results)
    print(frame[["arm", "seed", "threshold", "tp", "fn", "fp", "tn", "pr_auc"]].round(3).to_string(index=False))
    print("\ntest results, mean ± standard deviation over 3 seeds")
    print(table.to_string())
    print(f"\nsaved {results_folder} and {release}")


if __name__ == "__main__":
    main()
