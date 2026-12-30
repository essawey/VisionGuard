"""Simple inspection rules without reinforcement learning (Task 07-C).

Usage, from the repository folder, after score_boards.py:
    python -m phase5_rl.baselines

The trained policy of Task 07-D has to beat these rules. Each rule opens tiles in some order,
stops with FAIL as soon as a tile reaches the scorer's threshold, and otherwise ends with PASS.
The rules only read saved scores, so this needs no GPU and no photos. The test split is not used.

It writes baseline_table.csv and tile_budget.csv to phase5_rl/baselines.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import detection_metrics
from phase5_rl.env import FAIL, PASS, REFER, InspectionEnv, Rewards, load_boards
from phase5_rl.scorer import SCORER
from phase5_rl.tiles import CORNERS, HEIGHT, TILE_SIZE, TILES

OUT = Path("phase5_rl/baselines")
BUDGET = 3
RANDOM_REPEATS = 100


# ---- the order in which a rule opens the tiles ----

def fixed(*tiles):
    return lambda overview: tiles


def centre_then_pins(overview):
    """Tile 4, then the tile at the pins: 7 if they point down, 1 if they point up."""
    return (4, 7) if overview[1] else (4, 1)


def random_order(seed):
    random = np.random.default_rng(seed)
    return lambda overview: random.permutation(TILES)


def saliency_map(photo):
    """Spectral residual saliency (Hou and Zhang, 2007): high where a picture breaks its own pattern."""
    spectrum = np.fft.fft2(photo)
    log_size = np.log(np.abs(spectrum) + 1e-8)
    residual = log_size - blur(log_size)
    return blur(np.abs(np.fft.ifft2(np.exp(residual + 1j * np.angle(spectrum)))) ** 2)


def blur(picture):
    """Average of every 3 x 3 square. The picture continues on the opposite side."""
    return sum(np.roll(picture, (r, c), axis=(0, 1)) for r in (-1, 0, 1) for c in (-1, 0, 1)) / 9


def most_salient_first(overview):
    """Tiles by their average saliency in the small photo. No training and no labels."""
    scale = HEIGHT // overview.shape[0]
    large = np.kron(saliency_map(overview), np.ones((scale, scale)))
    saliency = [large[top:top + TILE_SIZE, left:left + TILE_SIZE].mean() for top, left in CORNERS]
    return np.argsort(saliency)[::-1]


def priority_from_masks(boards):
    """A fixed order: each next tile shows a defect on the most boards that are still uncovered."""
    shows = boards.tile_labels[boards.labels == 1] == 1
    order = []
    while len(order) < TILES:
        uncovered = shows[~shows[:, order].any(axis=1)]
        # equal tiles, and the tiles left when all boards are covered: the more common one first
        order.append(max(set(range(TILES)) - set(order),
                         key=lambda t: (uncovered[:, t].sum(), shows[:, t].sum(), -t)))
    return order


# ---- playing the episodes ----

class Rule:
    """Opens tiles in a given order. It sees only the observation, like a trained policy.

    refer_from: refer the board to a person if no tile reached the threshold but one came this close.
    """

    def __init__(self, order, threshold, refer_from=None):
        self.order, self.threshold, self.refer_from = order, threshold, refer_from

    def __call__(self, observation, valid):
        if not observation["opened"].any():
            self.left = [int(tile) for tile in self.order(observation["overview"])]
        if observation["highest_score"] >= self.threshold:
            return FAIL
        if self.left:
            return self.left.pop(0)
        if self.refer_from is not None and observation["highest_score"] >= self.refer_from:
            return REFER
        return PASS


def play(env, count, policy):
    """One episode per board, as photographed (view 0). A trained policy can be graded here too."""
    episodes = []
    for board in range(count):
        observation, total = env.reset(board), 0
        while not env.done:
            observation, reward, _, info = env.step(policy(observation, env.valid()))
            total += reward
        episodes.append({"label": info["label"], "outcome": info["outcome"],
                         "tiles": len(info["opened"]), "reward": total})
    return pd.DataFrame(episodes)


def all_at_once(labels, scores, threshold, cost):
    """Episodes of a detector that sees everything in one go, which costs as much as `cost` tiles."""
    failed = scores >= threshold
    outcome = np.where(failed == labels, "correct", np.where(failed, "false_reject", "missed_defect"))
    return pd.DataFrame({"label": labels, "outcome": outcome,
                         "reward": [getattr(Rewards(), name) - cost for name in outcome]})


def summarise(episodes):
    defective = episodes["label"] == 1
    count = lambda rows, name: int((rows["outcome"] == name).sum())
    return {
        "defects_found": count(episodes[defective], "correct"),
        "defects_missed": count(episodes, "missed_defect"),
        "defects_referred": count(episodes[defective], "refer"),
        "defective_boards": int(defective.sum()),
        "good_rejected": count(episodes, "false_reject"),
        "good_referred": count(episodes[~defective], "refer"),
        "good_boards": int((~defective).sum()),
        "mean_reward": episodes["reward"].mean(),
    }


def choose_refer_from(boards, tiles, threshold):
    """The cutoff with the highest reward on these boards."""
    highest = boards.scores[:, 0][:, list(tiles)].max(axis=1)
    cutoffs = np.unique(highest[highest < threshold])
    env = InspectionEnv(boards, BUDGET)
    rewards = [play(env, len(boards), Rule(fixed(*tiles), threshold, cutoff))["reward"].mean()
               for cutoff in cutoffs]
    return float(cutoffs[np.argmax(rewards)])


# ---- measured time ----

def load_times():
    """Median milliseconds of every step, from Task 07-A."""
    table = pd.read_csv(Path(SCORER) / "tile_cost.csv")
    gpu = ~table["hardware"].str.startswith("CPU")
    return {name: rows.set_index("step")["median_ms"] for name, rows in (("cpu", table[~gpu]), ("t4", table[gpu]))}


def add_times(row, times, tiles=None, step=None):
    """Time per board. Opening the photo always happens on the CPU."""
    opening = times["cpu"]["open the photo for v1.0 (224 x 224)" if step and "v1.0" in step
                           else "open the photo for tiles (672 x 504)"]
    for name in ("t4", "cpu"):
        scoring = times[name][step] if step else tiles * times[name]["one tile: cut and score"]
        row[f"scoring_ms_{name}"] = scoring
        row[f"total_ms_{name}"] = opening + scoring
    return row


def main():
    train, val = load_boards("train"), load_boards("val")
    threshold, times = float(train.threshold), load_times()
    priority = priority_from_masks(train)
    refer_from = choose_refer_from(train, (4, 7), threshold)
    print(f"order from the masks of the training boards: {priority}")
    print(f"a tile counts as a defect from {threshold:.3f}, and the refer rule refers from {refer_from:.3f}\n")

    v1 = pd.read_csv(OUT / "v1_val_scores.csv", dtype={"score": np.float32})
    assert (v1["image"] == val.images).all() and (v1["label"] == val.labels).all(), "the boards differ"
    v1_threshold = np.float32(json.loads(Path("models/v1.0/config.json").read_text())["threshold"])

    table, curve = [], []
    for split, boards in (("train", train), ("val", val)):
        def grade(name, order, budget=BUDGET, overview="pins", refer=None):
            env = InspectionEnv(boards, budget, overview)
            episodes = play(env, len(boards), Rule(order, threshold, refer))
            row = {"boards": split, "rule": name, "tiles_opened": episodes["tiles"].mean(), **summarise(episodes)}
            return add_times(row, times, tiles=row["tiles_opened"])

        def grade_random(budget=BUDGET):
            repeats = pd.DataFrame([grade("random order", random_order(seed), budget)
                                    for seed in range(RANDOM_REPEATS)])
            numbers = repeats.select_dtypes("number")
            return {**repeats.iloc[0], **numbers.mean(), "defects_found_sd": numbers["defects_found"].std()}

        def grade_at_once(name, scores, limit, step):
            cost = times["t4"][step] / times["t4"]["one tile: cut and score"]
            return add_times({"boards": split, "rule": name,
                              **summarise(all_at_once(boards.labels, scores, limit, cost))}, times, step=step)

        if split == "val":  # v1.0 was trained on all training boards, so its scores there mean nothing
            table.append(grade_at_once("v1.0 on the whole photo", v1["score"].to_numpy(), v1_threshold,
                                       "v1.0 on the whole photo at 224 x 224"))
        table += [
            grade_at_once("all 9 tiles in one batch", boards.scores[:, 0].max(axis=1), threshold,
                          "9 tiles in one batch"),
            grade_random(),
            grade("tiles 0, 1, 2", fixed(0, 1, 2)),
            grade("most salient 3 tiles", most_salient_first, overview="photo"),
            grade("tile 4, then 7", fixed(4, 7)),
            grade("tile 4, then the pin side", centre_then_pins),
            grade("tile 4, then 7, refer if unsure", fixed(4, 7), refer=refer_from),
            grade(f"tiles {', '.join(map(str, priority[:BUDGET]))}, from training masks", fixed(*priority)),
        ]
        for budget in range(1, TILES + 1):
            curve += [{"budget": budget, **row} for row in (
                grade_random(budget),
                grade("tiles 0 to 8 in order", fixed(*range(TILES)), budget),
                grade("most salient first", most_salient_first, budget, "photo"),
                grade("order from training masks", fixed(*priority), budget))]

    # every decision must follow the same rule as in Task 07-A
    for split, boards in (("train", train), ("val", val)):
        metrics = detection_metrics(boards.labels, boards.scores[:, 0].max(axis=1), threshold)
        ends = [row for row in curve if row["boards"] == split and row["budget"] == TILES]
        assert all((row["defects_found"], row["good_rejected"]) == (metrics["tp"], metrics["fp"]) for row in ends)

    table, curve = pd.DataFrame(table), pd.DataFrame(curve)
    table.to_csv(OUT / "baseline_table.csv", index=False, float_format="%.4f")
    curve.to_csv(OUT / "tile_budget.csv", index=False, float_format="%.4f")

    names = {"train": "TRAINING boards, scored by models that have not seen them. The refer cutoff and the order "
                      "from\nmasks were chosen on these boards, so those two rules look a little too good here.",
             "val": "VALIDATION boards. Both thresholds were chosen on them, so every row looks too good."}
    shown = {"rule": "rule", "defects_found": "found", "defects_missed": "missed", "defects_referred": "referred",
             "good_rejected": "good_rejected", "good_referred": "good_referred", "tiles_opened": "tiles",
             "scoring_ms_t4": "scoring_ms", "total_ms_t4": "total_ms", "mean_reward": "reward"}
    for split, rows in table.groupby("boards", sort=False):
        print(f"{names[split]}\n{rows['defective_boards'].iloc[0]:.0f} defective and "
              f"{rows['good_boards'].iloc[0]:.0f} good boards, time per board on a Tesla T4")
        print(rows[list(shown)].rename(columns=shown).round(2).to_string(index=False, na_rep="-"), "\n")
    print("defects found, by the number of tiles that may be opened")
    print(curve.pivot_table(index=["boards", "rule"], columns="budget", values="defects_found", sort=False)
          .round(1).to_string())
    print(f"\nALL CHECKS PASSED, saved in {OUT}. The test split was not used.")


if __name__ == "__main__":
    main()
