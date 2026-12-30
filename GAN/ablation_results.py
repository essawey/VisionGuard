"""Grade the nine ablation models on the real test photos and release gan_v1.0 (Tasks 03-F, 03-G, 03-H).

    python -m GAN.ablation_results --data-root data

gan_v1.0 is the G2 model with the best validation PR-AUC. The test results do not choose it.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from GAN.ablation import ACCEPTED, ARMS, RUNS
from phase1_baseline.models import build_model
from phase1_baseline.release import save_release
from phase3_attacks.common import SPLIT_CSV, best_device, load_photos, scores_of, wilson

OUT = Path("GAN/results/ablation")
SEEDS = (0, 1, 2)
DRAWS = 10_000
METRICS = ["recall", "false_accept_rate", "false_reject_rate", "precision", "f1", "auroc", "pr_auc"]


def boot(labels, statistic, seed=0):
    """95% interval of a statistic when the test boards are drawn again, separately per class."""
    rng = np.random.default_rng(seed)
    bad, good = np.flatnonzero(labels == 1), np.flatnonzero(labels == 0)
    values = [statistic(np.concatenate([rng.choice(bad, len(bad)), rng.choice(good, len(good))]))
              for _ in range(DRAWS)]
    return np.percentile(values, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--device", default=best_device())
    parser.add_argument("--no-release", action="store_true")
    args = parser.parse_args()
    from evaluate import detection_metrics

    images, labels, paths = load_photos("test", args.data_root)
    y = labels.numpy().astype(int)
    split = pd.read_csv(SPLIT_CSV).set_index("image")
    types = np.array([split.loc[p, "defect_type"] for p in paths])
    runs, scores, rejected = [], {}, {}
    for arm in ARMS:
        for seed in SEEDS:
            folder = RUNS / arm / f"seed{seed}"
            config = json.loads((folder / "config.json").read_text())
            model = build_model("c")
            model.load_state_dict(torch.load(folder / "model.pt", weights_only=True))
            s = scores_of(model.to(args.device).eval(), images, args.device).numpy()
            scores[arm, seed], rejected[arm, seed] = s, s >= config["threshold"]
            runs.append({"arm": arm, "seed": seed, "val_pr_auc": config["val_pr_auc"],
                         "best_epoch": config["best_epoch"], "updates": config["updates"],
                         **detection_metrics(y, s, config["threshold"])})
    OUT.mkdir(parents=True, exist_ok=True)
    runs = pd.DataFrame(runs)
    runs.to_csv(OUT / "runs.csv", index=False)
    table = runs.groupby("arm")[["val_pr_auc", *METRICS]].agg(["mean", "std"])
    table.columns = [f"{a}_{b}" for a, b in table.columns]
    table.to_csv(OUT / "arms.csv")
    pd.DataFrame({"image": paths, "label": y, "defect_type": types,
                  **{f"{a}_seed{s}": v for (a, s), v in scores.items()}}).to_csv(OUT / "test_scores.csv", index=False)

    def mean_pr(arm, i):
        return np.mean([average_precision_score(y[i], scores[arm, s][i]) for s in SEEDS])

    def mean_recall(arm, i):
        return np.mean([rejected[arm, s][i][y[i] == 1].mean() for s in SEEDS])

    def mean_frr(arm, i):
        return np.mean([rejected[arm, s][i][y[i] == 0].mean() for s in SEEDS])

    everything, rows = np.arange(len(y)), []
    for a, b in (("G1", "G0"), ("G2", "G1"), ("G2", "G0")):
        for name, f in (("pr_auc", mean_pr), ("recall", mean_recall), ("false_reject_rate", mean_frr)):
            low, high = boot(y, lambda i: f(a, i) - f(b, i))
            rows.append({"difference": f"{a} - {b}", "metric": name, "value": f(a, everything) - f(b, everything),
                         "low": low, "high": high, "clear": bool(low > 0 or high < 0)})
    pd.DataFrame(rows).to_csv(OUT / "differences.csv", index=False)

    # One board counts once: found = found by at least two of the three seeds
    rows = []
    for t in [*sorted(set(types[y == 1])), "all defects"]:
        mask = (y == 1) if t == "all defects" else (types == t)
        row = {"defect_type": t, "boards": int(mask.sum())}
        for arm in ARMS:
            votes = np.sum([rejected[arm, s][mask] for s in SEEDS], axis=0) >= 2
            low, high = wilson(int(votes.sum()), len(votes))
            row |= {f"{arm}_found": int(votes.sum()), f"{arm}_low": low, f"{arm}_high": high,
                    f"{arm}_mean_recall": float(np.mean([rejected[arm, s][mask].mean() for s in SEEDS]))}
        row["G2_minus_G1_mean_recall"] = row["G2_mean_recall"] - row["G1_mean_recall"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT / "by_defect_type.csv", index=False)

    best = runs[runs["arm"] == "G2"].sort_values(["val_pr_auc", "seed"], ascending=[False, True]).iloc[0]
    folder = RUNS / "G2" / f"seed{int(best['seed'])}"
    config = json.loads((folder / "config.json").read_text())
    if not args.no_release and not Path("models/gan_v1.0").exists():
        release = {"version": "gan_v1.0", "arm": "c", "model": "ResNet-18, layer4 and the last layer trained",
                   "ablation_arm": "G2", "image_size": 224, "threshold": config["threshold"],
                   "threshold_rule": "lowest cost on validation, one missed defect = 10 false rejects",
                   "seed": config["seed"], "best_epoch": config["best_epoch"], "val_pr_auc": config["val_pr_auc"],
                   "real_images": config["real_images"], "gan_images": config["gan_images"],
                   "gan_images_folder": str(ACCEPTED), "split": SPLIT_CSV.name}
        s = scores["G2", config["seed"]]
        save_release("models/gan_v1.0", folder / "model.pt", release,
                     {"split": "test", "seed": config["seed"], **detection_metrics(y, s, config["threshold"])})
        print("released models/gan_v1.0, seed", config["seed"])
    for name in ("runs", "arms", "differences", "by_defect_type"):
        print(f"\n{name}\n" + pd.read_csv(OUT / f"{name}.csv").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
