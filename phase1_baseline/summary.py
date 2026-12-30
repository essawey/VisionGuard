"""Mean and standard deviation over the finished seeds of each arm.

Usage: python -m phase1_baseline.summary OUT
"""
import json
import sys
from pathlib import Path

import pandas as pd

COLUMNS = ["pr_auc", "auroc", "recall", "false_accept_rate", "false_reject_rate", "precision",
           "f1", "balanced_accuracy", "training_seconds", "parameters",
           "trained_parameters", "latency_ms", "peak_gpu_memory_mb", "peak_training_memory_mb"]

out = Path(sys.argv[1])
runs = [json.loads(p.read_text()) for p in sorted(out.glob("arm_*/seed*/metrics.json"))]
if not runs:
    sys.exit(f"no finished runs in {out}")
table = pd.DataFrame(runs)
sizes = {run["settings"]["image_size"] for run in runs}
if len(sizes) > 1:
    sys.exit(f"{out} mixes image sizes {sorted(sizes)}, so its arms cannot be compared")
print(table[["arm", "seed", "best_epoch", "pr_auc", "auroc", "recall", "false_reject_rate"]]
      .round(3).to_string(index=False))

rows = {}
for arm, group in table.groupby("arm"):
    numbers = group[COLUMNS].astype(float)
    rows[f"arm {arm} ({len(group)} seeds)"] = [
        f"{m:,.3f} ± {s:,.3f}" for m, s in zip(numbers.mean(), numbers.std())]
summary = pd.DataFrame(rows, index=COLUMNS)
print("\nvalidation results, mean ± standard deviation")
print(summary.to_string())
summary.to_csv(out / "summary_val.csv", encoding="utf-8-sig")
