"""Final comparison on the test split: does reinforcement learning stay? (Task 07-E)

Usage, from the repository folder:
    python -m phase5_rl.final_comparison --data-root DATA --check   validation boards only
    python -m phase5_rl.final_comparison --data-root DATA           the test split, once
    python -m phase5_rl.final_comparison --show                     print the saved results again

Nothing is chosen here. The tile scorer, its threshold, the 5 DQN agents, the cutoffs of the
rules and v1.0 were all fixed before. The decision rule was also written down before any tile of
a test board was scored:

    Keep the DQN only if, against every rival in RIVALS and at the same defect recall,
    1. its measured scoring time per board is lower (95% interval completely below 0), and
    2. as used, it misses at most MATERIAL more defects than the rival (mean over the 5 agents).

This is the decision gate of the project brief: lower measured cost without a material increase
in missed defects, compared with strong baselines that do not use reinforcement learning.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phase1_baseline.final_test import TOLERANCE
from phase1_baseline.release import load_release
from phase1_baseline.train import SPLIT_CSV, git_commit
from phase5_rl.baselines import BUDGET, Rule, all_at_once, centre_then_pins, fixed, load_times, summarise
from phase5_rl.dqn import OUT as DQN
from phase5_rl.dqn import SEEDS, CutoffRule, grade, load_agent
from phase5_rl.env import BOARDS, TILES, InspectionEnv, load_boards
from phase5_rl.score_boards import PINS, make_thumbnails, score_views
from phase5_rl.scorer import load_scorer, score_patch
from phase5_rl.sensitivity import OUT, rejected_at_recall
from phase5_rl.tile_cost import load_whole, score_all_at_once
from phase5_rl.tiles import cut_tile, load_split, tile_labels

TEST_BOARDS = Path(BOARDS) / "test.npz"
V1, BATCH, RULE, PIN_SIDE, AGENT = ("v1.0 on the whole photo", "all 9 tiles in one batch", "may stop early",
                                    "tile 4, then pin side", "DQN")
RIVALS = (RULE, PIN_SIDE, V1)
MATERIAL = 1  # boards
REPEATS = 5   # every board is timed this often, and the median counts
RECALLS = (0.90, 0.95, 1.00)


# ---- the policies ----

def load_policies(threshold):
    """name: [(seed, policy, may it refer)]. A rule has no seed."""
    saved = json.loads((DQN / "rule_cutoffs.json").read_text())
    rule = lambda kind: CutoffRule(**saved[f"rule: may stop early, {kind}"])
    return {
        "tile 4 only": [(-1, Rule(fixed(4), threshold), False)],
        "tile 4, then 7": [(-1, Rule(fixed(4, 7), threshold), False)],
        PIN_SIDE: [(-1, Rule(centre_then_pins, threshold), False)],
        RULE: [(-1, rule("no_refer"), False)],
        AGENT: [(seed, load_agent("no_refer", seed), False) for seed in SEEDS],
        f"{RULE}, with REFER": [(-1, rule("refer"), True)],
        f"{AGENT}, with REFER": [(seed, load_agent("refer", seed), True) for seed in SEEDS],
    }


def decide(boards, v1_scores, v1_threshold):
    """What every policy does on every board. `score` is the evidence it had at the end."""
    cost = load_times()["t4"] / load_times()["t4"]["one tile: cut and score"]  # in tiles, as in 07-C
    results = []
    for name, scores, limit, step in ((V1, v1_scores, v1_threshold, "v1.0 on the whole photo at 224 x 224"),
                                      (BATCH, boards.scores[:, 0].max(axis=1), boards.threshold,
                                       "9 tiles in one batch")):
        episodes = all_at_once(boards.labels, scores, limit, cost[step])
        results.append(episodes.assign(image=boards.images, score=scores, policy=name, seed=-1))
    for name, versions in load_policies(float(boards.threshold)).items():
        for seed, policy, allow_refer in versions:
            episodes = grade(policy, boards, allow_refer).assign(policy=name, seed=seed)
            opened = [[int(t) for t in row.split()] for row in episodes["opened"]]
            episodes["score"] = [boards.scores[i, 0, tiles].max() if tiles else 0.0
                                 for i, tiles in enumerate(opened)]
            results.append(episodes)
    return pd.concat(results, ignore_index=True)


# ---- measured time ----

class LiveEnv(InspectionEnv):
    """The same environment, but a tile is only cut and scored at the moment it is opened."""

    def __init__(self, boards, photos, scorer, allow_refer):
        super().__init__(boards, BUDGET, allow_refer=allow_refer)
        self.photos, self.scorer = photos, scorer

    def reset(self, board, view=0):
        self.photo = self.photos[board]
        super().reset(board, view)
        self._scores = np.zeros(TILES, dtype=np.float32)
        return self.observe()

    def step(self, action):
        if action < TILES and self.valid()[action]:
            self._scores[action] = score_patch(self.scorer, cut_tile(self.photo, action))
        return super().step(action)


def play_live(env, board, policy):
    observation = env.reset(board)
    while not env.done:
        observation, _, _, info = env.step(policy(observation, env.valid()))
    return info


def measure_times(boards, photos, wholes, scorer, v1, device):
    """Milliseconds per board, from the opened photo to the decision, one board at a time.

    The time of the policy itself, such as the DQN's network, is included. The policies take
    turns on every board, so a slow moment of the computer does not hit only one of them.
    """
    envs = {refer: LiveEnv(boards, photos, scorer, refer) for refer in (False, True)}
    jobs = [(V1, -1, lambda i: score_patch(v1, wholes[i])),
            (BATCH, -1, lambda i: score_all_at_once(scorer, photos[i], device))]
    for name, versions in load_policies(float(boards.threshold)).items():
        jobs += [(name, seed, lambda i, policy=policy, env=envs[refer]: play_live(env, i, policy))
                 for seed, policy, refer in versions]
    for i in range(10):  # the first runs are slower than normal
        for _, _, job in jobs:
            job(i)
    taken = np.empty((len(jobs), len(boards), REPEATS))
    random = np.random.default_rng(0)
    for repeat in range(REPEATS):
        for i in range(len(boards)):
            for j in random.permutation(len(jobs)):
                start = time.perf_counter()
                jobs[j][2](i)
                taken[j, i, repeat] = (time.perf_counter() - start) * 1000
    return pd.concat([pd.DataFrame({"policy": name, "seed": seed, "image": boards.images, "ms": ms})
                      for (name, seed, _), ms in zip(jobs, np.median(taken, axis=2))])


# ---- comparing ----

def wilson(found, count, z=1.96):
    """95% interval for a share."""
    share, middle = found / count, 1 + z * z / count
    half = z * np.sqrt(share * (1 - share) / count + z * z / (4 * count * count)) / middle
    centre = (share + z * z / (2 * count)) / middle
    return centre - half, centre + half


def make_results(episodes):
    """One row per policy and seed."""
    rows = []
    for (policy, seed), one in episodes.groupby(["policy", "seed"], sort=False):
        labels, scores = one["label"].to_numpy(), one["score"].to_numpy()
        row = {"policy": policy, "seed": seed, "tiles": one["tiles"].mean(), **summarise(one), "ms": one["ms"].mean()}
        for recall in RECALLS:
            row[f"rejected_at_{recall:.0%}"] = rejected_at_recall(labels, scores, recall)
        rows.append(row)
    return pd.DataFrame(rows)


def compare(episodes, results, repeats=10000):
    """The DQN against every rival: time, missed defects, and good boards rejected at equal recall."""
    random, rows = np.random.default_rng(0), []
    per_board = lambda name: episodes[episodes["policy"] == name].groupby("image")["ms"].mean()  # over the seeds
    agents = results[results["policy"] == AGENT]
    for rival in RIVALS:
        difference = (per_board(AGENT) - per_board(rival)).to_numpy()
        means = [difference[random.integers(len(difference), size=len(difference))].mean() for _ in range(repeats)]
        low, high = np.quantile(means, [0.025, 0.975])
        other = results[results["policy"] == rival].iloc[0]
        rival_rows = episodes[episodes["policy"] == rival]
        # every agent is compared with the rival at the recall that this agent reached
        equal = [rejected_at_recall(rival_rows["label"].to_numpy(), rival_rows["score"].to_numpy(),
                                    agent["defects_found"] / agent["defective_boards"])
                 if agent["defects_found"] else 0 for _, agent in agents.iterrows()]
        more_missed = agents["defects_missed"].mean() - other["defects_missed"]
        rows.append({
            "rival": rival, "ms_difference": difference.mean(), "ms_low": low, "ms_high": high,
            "more_missed": more_missed, "dqn_rejected": agents["good_rejected"].mean(),
            "rival_rejected_at_dqn_recall": np.mean(equal),
            "faster": bool(high < 0), "not_materially_worse": bool(more_missed <= MATERIAL),
        })
    table = pd.DataFrame(rows)
    table["passes"] = table["faster"] & table["not_materially_worse"]
    return table


def show(folder):
    results, gate = pd.read_csv(folder / "results.csv"), pd.read_csv(folder / "decision.csv")
    info = json.loads((folder / "config.json").read_text())
    defective, good = int(results["defective_boards"].iloc[0]), int(results["good_boards"].iloc[0])
    print(f"\n{info['split'].upper()} boards: {defective} defective and {good} good, {info['hardware']}")
    names = {"defects_found": "found", "defects_missed": "missed", "defects_referred": "referred",
             "good_rejected": "good_rejected", "good_referred": "good_referred", "tiles": "tiles", "ms": "ms",
             "mean_reward": "reward"}
    means = results.groupby("policy", sort=False)[[*names, *(f"rejected_at_{r:.0%}" for r in RECALLS)]].mean()
    print("\nas used, mean over the 5 agents for the DQN. ms = measured scoring time per board")
    print(means[list(names)].rename(columns=names).round(2).to_string(na_rep="-"))
    print("\nequal recall: good boards rejected if every policy has to find this share of the defects")
    plain = means[~means.index.str.contains("REFER")]
    print(plain[[c for c in plain if c.startswith("rejected_at")]].rename(columns=lambda c: c[12:]).round(1).to_string())
    print("\n95% interval of the recall")
    for name in (V1, RULE, PIN_SIDE, AGENT):
        found = means.loc[name, "defects_found"]
        print(f"  {name:24} {found:.1f} of {defective}: {' to '.join(f'{v:.0%}' for v in wilson(found, defective))}")
    print("\neach agent")
    agents = results[results["policy"] == AGENT]
    print(agents[["seed", *names]].rename(columns=names).round(2).to_string(index=False))
    print("\ndecision gate: DQN minus rival, time with a 95% interval")
    print(gate.round(2).T.to_string(header=False))
    if info["split"] == "test":
        print(f"\nDECISION: {'KEEP' if gate['passes'].all() else 'DROP'} the DQN")
    else:
        print("\nThis was only a rehearsal. The decision is made on the test split.")


# ---- main ----

def v1_scores(split, images):
    """Saved whole-photo scores. v1.0 was tested once in Task 02-F, so it is not run on test again."""
    path, column = {"val": ("phase5_rl/baselines/v1_val_scores.csv", "score"),
                    "test": ("phase1_baseline/results/test_scores.csv", "arm_c_seed0")}[split]
    table = pd.read_csv(path)
    assert (table["image"] == images).all(), f"{path}: the boards differ"
    return table[column].to_numpy(dtype=np.float32)


def build_test_boards(rows, photos, masks, scorer, device, threshold):
    """Score the test boards and save them like the other splits."""
    pins = pd.read_csv(PINS).set_index("image")["pins"]
    np.savez_compressed(
        TEST_BOARDS, images=rows["image"].to_numpy(dtype=str), labels=rows["label"].to_numpy(),
        tile_labels=torch.stack([tile_labels(mask) for mask in masks]).numpy(), thumbnails=make_thumbnails(photos),
        pins_down=(pins[rows["image"]] == "down").to_numpy(), scores=score_views(scorer, photos, device),
        threshold=threshold)
    return load_boards("test")


def check_validation(photos, boards, scorer, device):
    """Stop unless the scorer gives the saved validation scores on this computer."""
    difference = np.abs(score_views(scorer, photos, device) - boards.scores).max()
    print(f"validation tiles: same scores as saved (largest difference {difference:.1e})")
    if not difference <= TOLERANCE:
        raise SystemExit("the scores differ too much, so stop here")


def run(split, args, folder):
    device = args.device
    scorer, config = load_scorer(device=device)
    v1, v1_config = load_release("models/v1.0", device)
    val_rows, val_photos, _ = load_split(SPLIT_CSV, args.data_root, "val")
    val = load_boards("val")
    assert (val_rows["image"] == val.images).all()
    check_validation(val_photos, val, scorer, device)

    if split == "val":
        rows, photos, boards = val_rows, val_photos, val
    else:
        print("\nrunning the final test ...", flush=True)
        rows, photos, masks = load_split(SPLIT_CSV, args.data_root, "test")
        if TEST_BOARDS.exists():  # an earlier run was interrupted after scoring
            print("the test boards were already scored, so their saved scores are used")
            boards = load_boards("test")
        else:
            boards = build_test_boards(rows, photos, masks, scorer, device, config["threshold"])
    wholes = [load_whole(Path(args.data_root) / name) for name in rows["image"]]
    episodes = decide(boards, v1_scores(split, boards.images), np.float32(v1_config["threshold"]))
    folder.mkdir(parents=True, exist_ok=True)
    episodes.to_csv(folder / "episodes.csv", index=False)  # saved before the timing, which could fail

    print("measuring the time per board ...", flush=True)
    times = measure_times(boards, photos, wholes, scorer, v1, device)
    episodes = episodes.merge(times, on=["policy", "seed", "image"], validate="one_to_one")
    episodes.to_csv(folder / "episodes.csv", index=False)
    results = make_results(episodes)
    results.to_csv(folder / "results.csv", index=False, float_format="%.4f")
    compare(episodes, results).to_csv(folder / "decision.csv", index=False, float_format="%.4f")
    (folder / "config.json").write_text(json.dumps({
        "task": "07-E final comparison", "split": split, "agents": SEEDS, "budget": BUDGET, "rivals": RIVALS,
        "material_increase_in_missed_boards": MATERIAL, "timing_repeats": REPEATS,
        "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "torch": torch.__version__, "commit": git_commit()}, indent=2) + "\n")
    show(folder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--check", action="store_true", help="validation only, test is not used")
    parser.add_argument("--check-out", type=Path, default=Path("/tmp/final_check"), help="folder for --check")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    if args.show:
        show(OUT / "test")
        return
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("no GPU found. Turn on the GPU in the notebook settings.")
    if args.check:
        run("val", args, args.check_out)
        print("ALL CHECKS PASSED. The test split was not used.")
        return
    if (OUT / "test" / "config.json").exists():  # written last
        raise SystemExit("The final test was already run. It is run only once. Use --show to see it again.")
    run("test", args, OUT / "test")
    print(f"saved in {OUT / 'test'}")


if __name__ == "__main__":
    main()
