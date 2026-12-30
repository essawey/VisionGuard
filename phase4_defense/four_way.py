"""The four-way comparison of the brief (Task 05-H), from the saved results of Phase 3.

    python -m phase4_defense.four_way
Results: phase4_defense/four_way.csv
"""
import pandas as pd

from phase3_attacks.attack_suite import RESULTS

MODELS = {"v1.0": "Baseline (Phase 1)", "gan_v1.0": "GAN-augmented (Phase 2)", "v2.0": "Defended (Phase 4)"}
ROWS = [("suite", "clean", 0), ("suite", "PGD-10", 1), ("suite", "PGD-10", 2), ("suite", "PGD-10", 4),
        ("suite", "PGD-10", 8), ("heldout", "PGD-100 x5", 4), ("heldout", "PGD-L2-50 x3", 1), ("heldout", "Square", 4)]


def main():
    out = []
    for name, title in MODELS.items():
        tables = {kind: pd.read_csv(RESULTS / f"{kind}_{name}_test.csv") for kind in ("suite", "heldout")}
        for kind, attack, budget in ROWS:
            table = tables[kind]
            size = table["eps_255"] if kind == "suite" else table["budget"]
            row = table[table["attack"].str.startswith(attack) & (size == budget)]
            assert len(row) == 1, (name, attack, budget, len(row))
            row = row.iloc[0]
            out.append({"model": title, "version": name, "set": kind, "attack": row["attack"], "budget": budget,
                        "defects_found": int(row["defects"] - row["missed_defects"]), "defects": int(row["defects"]),
                        "recall": row["recall"], "recall_low": row["recall_low"], "recall_high": row["recall_high"],
                        "good_rejected": int(row["rejected_good"]), "good": int(row["good"]), "auroc": row["auroc"]})
    out = pd.DataFrame(out)
    out.to_csv("phase4_defense/four_way.csv", index=False)
    out["found / rejected"] = out["defects_found"].astype(str) + " / " + out["good_rejected"].astype(str)
    out["photos"] = out["attack"] + " " + out["budget"].astype(str)
    print(out.pivot(index="photos", columns="version", values="found / rejected").loc[out["photos"].unique(), list(MODELS)].to_string())


if __name__ == "__main__":
    main()
