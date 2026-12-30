"""Create the frozen pcb1 split. Usage: python make_split.py DATA_ROOT OUT_CSV"""
import csv, random, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
from PIL import Image

SEED, VAL, TEST, DUP = 42, 0.20, 0.20, 0.985
root, out = Path(sys.argv[1]), Path(sys.argv[2])

# 1. Read the inventory and skip corrupt files
rows, thumbs = [], []
with open(root / "pcb1" / "image_anno.csv", newline="") as f:
    for r in csv.DictReader(f):
        try:
            with Image.open(root / r["image"]) as im:
                t = np.asarray(im.convert("L").resize((64, 64)), np.float32).ravel()
            if r["mask"]:
                with Image.open(root / r["mask"]) as m:
                    m.load()
        except OSError as e:
            print("CORRUPT, skipped:", r["image"], e)
            continue
        kind = r["label"]
        rows.append({"image": r["image"], "mask": r["mask"] or "",
                     "label": int(kind != "normal"), "defect_type": kind})
        t = t - t.mean()
        thumbs.append(t / np.linalg.norm(t))

# 2. Put near-duplicates in one group, so they never cross splits
X = np.stack(thumbs)
sim = X @ X.T
group = list(range(len(rows)))
for a, b in zip(*np.where(np.triu(sim, 1) > DUP)):
    print("near-duplicate:", rows[a]["image"], rows[b]["image"])
    old, new = group[b], group[a]
    group = [new if g == old else g for g in group]

# 3. Split each defect type separately (images with 2+ defects count as "mixed")
strata = defaultdict(lambda: defaultdict(list))
owner = {}
for i, r in enumerate(rows):
    kind = "mixed" if "," in r["defect_type"] else r["defect_type"]
    kind = owner.setdefault(group[i], kind)
    strata[kind][group[i]].append(i)
rng = random.Random(SEED)
for kind in sorted(strata):
    groups = [strata[kind][g] for g in sorted(strata[kind])]
    rng.shuffle(groups)
    n = sum(map(len, groups))
    n_test, n_val, done = round(n * TEST), round(n * VAL), 0
    for g in groups:
        s = "test" if done < n_test else "val" if done < n_test + n_val else "train"
        for i in g:
            rows[i]["split"], rows[i]["group"] = s, group[i]
        done += len(g)

# 4. Save and check
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", newline="") as f:
    w = csv.DictWriter(f, ["image", "mask", "label", "defect_type", "split", "group"],
                       lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
seen = defaultdict(set)
for r in rows:
    seen[r["group"]].add(r["split"])
assert all(len(s) == 1 for s in seen.values()), "a group crosses splits"
count = Counter((r["split"], r["label"]) for r in rows)
for s in ("train", "val", "test"):
    print(f"{s:5} normal={count[s, 0]} defect={count[s, 1]}")
print("total", len(rows))
