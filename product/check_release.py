"""Does the product give the same answers as the research code? (evaluation matrix of the brief)

    cd product && python check_release.py --data-root ../data

Sends every test photo through the API and compares the score with the Phase 3 result
of the same photo. Also counts the decisions and measures the time of a full request.
Uses a temporary database, so the real history does not change.
"""
import argparse
import json
import os
import tempfile
import time

os.environ["STORAGE_DIR"] = tempfile.mkdtemp()  # must be set before the product is imported

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

import app

REFERENCE = "../phase3_attacks/results/boards_v2.0_pgd4.csv"

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="../data")
    args = parser.parse_args()
    table = pd.read_csv(REFERENCE)
    rows = []
    with TestClient(app.app) as client:
        for name in table["image"]:
            with open(os.path.join(args.data_root, name), "rb") as f:
                content = f.read()
            start = time.perf_counter()
            answer = client.post("/inspect", files={"file": (os.path.basename(name), content)})
            seconds = time.perf_counter() - start
            answer.raise_for_status()
            rows.append({**answer.json(), "request_ms": seconds * 1000})
        saved = len(client.get("/inspections?limit=1000").json())
    result = pd.DataFrame(rows)
    difference = np.abs(result["score"] - table["score_clean"])
    counts = pd.crosstab(table["label"].map({0: "good", 1: "defect"}), result["decision"])
    summary = {
        "photos": len(result), "saved_in_history": saved,
        "largest_score_difference": float(difference.max()),
        "photos_outside_light_limits": int(result["light_problem"].notna().sum()),
        "decisions": {k: {d: int(n) for d, n in row.items()} for k, row in counts.iterrows()},
        "request_ms_median": round(float(result["request_ms"].median()), 1),
        "request_ms_95": round(float(result["request_ms"].quantile(0.95)), 1),
    }
    with open("release_check.json", "w") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
