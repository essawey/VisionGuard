"""Does the conclusion about the DQN depend on the example rewards? (Task 07-E)

Usage, from the repository folder (CPU is enough):
    python -m phase5_rl.sensitivity train --parts FOLDER    train the agents, about 100 minutes on 4 cores
    python -m phase5_rl.sensitivity tables --parts FOLDER   compare them with the rules
    python -m phase5_rl.sensitivity show                    print the saved results

The rewards in the project brief are examples, so one reward at a time is changed. For every
change the DQN is trained again and the cutoffs of the rules are fitted again, on the same boards
and with the same rewards. Results are for training boards in the 5 parts of dqn.py, each graded
by agents and cutoffs that have not seen it. Validation and test boards are not used.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from phase5_rl.baselines import Rule, centre_then_pins, summarise
from phase5_rl.dqn import (FOLDS, KINDS, OUT as DQN, CutoffRule, Settings, choose_boards, fit_rule, grade,
                           reward_difference, split_parts, train_agent)
from phase5_rl.env import Rewards, load_boards

OUT = Path("phase5_rl/final")
SEEDS = (0, 1, 2)
RECALLS = (0.80, 0.85, 0.90, 0.95, 1.00)
STANDARD = "standard"
# name: the changed reward, and whether the policies may refer a board to a person
CHANGES = {
    "missed defect -20": (dict(missed_defect=-20), "no_refer"),
    "missed defect -50": (dict(missed_defect=-50), "no_refer"),
    "missed defect -200": (dict(missed_defect=-200), "no_refer"),
    "missed defect -500": (dict(missed_defect=-500), "no_refer"),
    "false reject -5": (dict(false_reject=-5), "no_refer"),
    "false reject -50": (dict(false_reject=-50), "no_refer"),
    "tile -0.2": (dict(tile=-0.2), "no_refer"),
    "tile -3": (dict(tile=-3), "no_refer"),
    "refer -1": (dict(refer=-1), "refer"),
}


def divide(boards, part):
    """The boards of one part, and all the others."""
    return choose_boards(boards, part), choose_boards(boards, np.setdiff1d(np.arange(len(boards)), part))


def run_job(job):
    name, seed, fold, folder = job
    file = Path(folder) / f"{name.replace(' ', '_')}_seed{seed}_part{fold}.csv"
    if file.exists():
        return
    torch.set_num_threads(1)
    changed, kind = CHANGES[name]
    rewards, boards = Rewards(**changed), load_boards("train")
    graded, seen = divide(boards, split_parts(boards)[fold])
    # the largest reward becomes 1, as with the standard rewards, so the other settings still fit
    settings = replace(Settings(), reward_scale=1 / max(abs(v) for v in asdict(rewards).values()))
    agent = train_agent(seen, seed, KINDS[kind], rewards, settings=settings)
    episodes = grade(agent, graded, KINDS[kind], rewards)
    episodes.insert(0, "seed", seed)
    episodes.to_csv(file, index=False)


def train(folder, workers):
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(name, seed, fold, folder) for seed in SEEDS for name in CHANGES for fold in range(FOLDS)]
    with ProcessPoolExecutor(workers) as pool:
        for done, _ in enumerate(pool.map(run_job, jobs), 1):
            if done % 9 == 0:
                print(f"{done} of {len(jobs)} agents trained", flush=True)


def grade_rules(boards, parts, kind, rewards):
    """The rules under these rewards. The cutoffs come from the boards that are not graded."""
    results = []
    for part in parts:
        graded, seen = divide(boards, part)
        rules = {"may stop early": CutoffRule(*fit_rule(seen, KINDS[kind], True, rewards)),
                 "tile 4, then pin side": Rule(centre_then_pins, float(boards.threshold))}
        for name, rule in rules.items():
            results.append(grade(rule, graded, KINDS[kind], rewards).assign(policy=name, seed=-1))
    return pd.concat(results)


def rejected_at_recall(labels, scores, recall):
    """Good boards rejected if the cutoff is lowered until this share of the defects is found."""
    needed = int(np.ceil(recall * (labels == 1).sum() - 1e-9))
    cutoff = np.sort(scores[labels == 1])[::-1][needed - 1]
    return int((scores[labels == 0] >= cutoff).sum())


def equal_recall():
    """Good boards rejected and tiles opened, if every policy has to find the same share of the defects.

    Each policy keeps the tiles it opened. Only the cutoff on their highest score is moved. This uses
    the results of Task 07-D: training boards graded by policies that have not seen them, and val.
    """
    episodes = pd.read_csv(DQN / "episodes.csv", dtype={"opened": str})
    names = {"DQN, no_refer": "DQN", "rule: may stop early, no_refer": "may stop early",
             "rule: tile 4, then pin side": "tile 4, then pin side", "rule: tile 4, then 7": "tile 4, then 7"}
    table = []
    for split in ("train", "val"):
        boards = load_boards(split)
        place = {image: i for i, image in enumerate(boards.images)}

        def add(policy, seed, tiles, labels, scores):
            table.append({"boards": split, "policy": policy, "seed": seed, "tiles": tiles,
                          **{f"{r:.0%}": rejected_at_recall(labels, scores, r) for r in RECALLS}})

        if split == "val":  # v1.0 has no fair scores on training boards
            v1 = pd.read_csv("phase5_rl/baselines/v1_val_scores.csv")
            add("v1.0 on the whole photo", -1, np.nan, v1["label"].to_numpy(), v1["score"].to_numpy())
        add("all 9 tiles in one batch", -1, 9, boards.labels, boards.scores[:, 0].max(axis=1))
        rows = episodes[(episodes["boards"] == split) & episodes["policy"].isin(names)]
        for (policy, seed), one in rows.groupby(["policy", "seed"], sort=False):
            scores = [boards.scores[place[image], 0, [int(t) for t in opened.split()]].max()
                      if isinstance(opened, str) else 0.0 for image, opened in zip(one["image"], one["opened"])]
            add(names[policy], seed, one["tiles"].mean(), one["label"].to_numpy(), np.array(scores))
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(table).to_csv(OUT / "equal_recall.csv", index=False, float_format="%.4f")


def make_tables(folder):
    boards = load_boards("train")
    parts, table = split_parts(boards), []
    standard = pd.read_csv(DQN / "episodes.csv", dtype={"opened": str})
    standard = standard[(standard["boards"] == "train") & (standard["policy"] == "DQN, no_refer")]
    for name, (changed, kind) in {STANDARD: ({}, "no_refer"), **CHANGES}.items():
        if name == STANDARD:
            dqn = standard
        else:
            dqn = pd.concat([pd.read_csv(folder / f"{name.replace(' ', '_')}_seed{seed}_part{fold}.csv")
                             for seed in SEEDS for fold in range(FOLDS)])
        assert (dqn.groupby("seed")["image"].nunique() == len(boards)).all(), f"{name}: a board is missing"
        episodes = pd.concat([dqn.assign(policy="DQN"), grade_rules(boards, parts, kind, Rewards(**changed))])
        episodes["boards"] = "train"
        for policy, rows in episodes.groupby("policy", sort=False):
            seeds = pd.DataFrame([{"tiles": r["tiles"].mean(), **summarise(r)} for _, r in rows.groupby("seed")])
            row = {"rewards": name, "policy": policy, **seeds.mean()}
            if policy != "DQN":
                row.update(zip(("dqn_minus_rule", "low", "high"), reward_difference(episodes, "train", "DQN", policy)))
            table.append(row)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(table).to_csv(OUT / "sensitivity.csv", index=False, float_format="%.4f")
    equal_recall()
    show()


def show():
    names = {"rewards": "rewards", "policy": "policy", "defects_found": "found", "defects_missed": "missed",
             "defects_referred": "referred", "good_rejected": "good_rejected", "good_referred": "good_referred",
             "tiles": "tiles", "mean_reward": "reward", "dqn_minus_rule": "dqn_minus_rule", "low": "low", "high": "high"}
    table = pd.read_csv(OUT / "sensitivity.csv")
    print("TRAINING boards, 59 defective and 602 good, graded by policies that have not seen them.\n"
          "dqn_minus_rule is the difference in mean reward, with a 95% interval")
    print(table[list(names)].rename(columns=names).round(2).to_string(index=False, na_rep="-"))
    print("\nEQUAL RECALL, standard rewards: good boards rejected if a policy has to find this share of the defects")
    table = pd.read_csv(OUT / "equal_recall.csv").drop(columns="seed")
    print(table.groupby(["boards", "policy"], sort=False).mean().round(2).to_string(na_rep="-"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("train", "tables", "show"))
    parser.add_argument("--parts", type=Path, help="folder for the results of the single agents")
    parser.add_argument("--workers", type=int, help="agents trained at the same time, default: one per core")
    args = parser.parse_args()
    if args.step == "show":
        show()
    elif args.parts is None:
        parser.error("--parts is needed")
    elif args.step == "train":
        train(args.parts, args.workers)
    else:
        make_tables(args.parts)


if __name__ == "__main__":
    main()
