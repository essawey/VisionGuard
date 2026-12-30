"""Which boards fail under attack? (Task 04-H)

    python -m phase3_attacks.failures
Uses the board tables that figures.py saves. Results: phase3_attacks/results/failures.csv
"""
import pandas as pd

from phase3_attacks.attack_suite import RESULTS
from phase3_attacks.common import SPLIT_CSV, TEAM


def main():
    info = pd.read_csv(SPLIT_CSV)[["image", "defect_type"]]
    pins = pd.read_csv(TEAM / "phase1_baseline/gallery/pin_direction.csv")
    info = info.merge(pins[["image", "pins"]], on="image", how="left")
    rows = []
    for path in sorted(RESULTS.glob("boards_*.csv")):
        table = pd.read_csv(path).merge(info, on="image")
        model = path.stem.removeprefix("boards_")
        for label, kind in ((1, "defect"), (0, "good")):
            part = table[table["label"] == label]
            # a mixed defect counts once, as "mixed"
            part = part.assign(defect_type=part["defect_type"].where(~part["defect_type"].str.contains(","), "mixed"))
            for group in ("defect_type", "pins"):
                if label == 0 and group == "defect_type":
                    continue
                for value, g in part.groupby(group):
                    wrong = (lambda column: int((~g[column]).sum() if label else g[column].sum()))
                    rows.append({"model": model, "boards": kind, "group": group, "value": value, "count": len(g),
                                 "wrong_clean": wrong("rejected_clean"), "wrong_attacked": wrong("rejected_attacked")})
    result = pd.DataFrame(rows)
    result.to_csv(RESULTS / "failures.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
