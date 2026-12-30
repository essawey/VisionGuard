"""Deep Q-Network that learns which tiles to open and when to stop (Task 07-D).

Usage, from the repository folder, after baselines.py (CPU is enough):
    python -m phase5_rl.dqn check      small checks with a known best answer, about 2 minutes
    python -m phase5_rl.dqn train      train all agents and write the results, 30 to 40 minutes on 4 cores
    python -m phase5_rl.dqn tables     compare the trained agents with the rules again, without training

Use a trained agent:
    from phase5_rl.dqn import load_agent
    agent = load_agent("no_refer", seed=0)
    action = agent(observation, env.valid())

The network predicts, for each of the 12 actions, the total reward that is still to come.
The agent takes the allowed action with the highest prediction.

Results come from two places:
    unseen parts   The training boards are split into 5 parts by source image. Each part is
                   graded by agents that were trained on the other 4.
    val            Graded by agents that were trained on all training boards.
The test split is not used.
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch import nn

from phase5_rl.baselines import OUT as BASELINES
from phase5_rl.baselines import BUDGET, Rule, add_times, centre_then_pins, fixed, load_times, play, summarise
from phase5_rl.env import (ACTIONS, FAIL, NAMES, PASS, REFER, THUMBNAIL, TILES, VIEWS, Boards, InspectionEnv,
                           Rewards, flatten, load_boards)

OUT = Path("phase5_rl/dqn")
SPLIT_CSV = "splits/pcb1.csv"
SEEDS = (0, 1, 2, 3, 4)
FOLDS = 5
KINDS = {"no_refer": False, "refer": True}  # may the agent send a board to a person?


@dataclass(frozen=True)
class Settings:
    """Chosen on the made-up boards of check() only, before any result on real boards was seen."""
    episodes: int = 40000
    hidden: int = 64
    batch_size: int = 128
    learn_every: int = 1           # steps played between two updates of the network
    learning_rate: float = 3e-3    # falls in a straight line to 0, so the last weights are stable
    replay_size: int = 50000       # steps kept in the replay buffer
    warm_up: int = 1000            # steps played before learning starts
    target_speed: float = 0.005    # the target network moves this part of the way after every update
    weight_decay: float = 0.3      # pulls weights to 0, against learning single boards by heart
    explore_until: float = 0.5     # part of the episodes in which random actions become rarer
    explore_end: float = 0.05      # share of random actions after that
    reward_scale: float = 0.01     # rewards from -100 to 10 become -1 to 0.1


# ---- the parts of a DQN ----

def make_network(inputs, hidden):
    return nn.Sequential(nn.Linear(inputs, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, ACTIONS))


def mask(values, valid):
    """Give every action that is not allowed the value minus infinity, so it is never the highest."""
    return values.masked_fill(~valid, -torch.inf)


class Replay:
    """The last steps the agent played. Learning from a random mix of them is more stable."""

    def __init__(self, size, inputs):
        self.state = torch.zeros(size, inputs)
        self.action = torch.zeros(size, dtype=torch.long)
        self.reward = torch.zeros(size)
        self.next_state = torch.zeros(size, inputs)
        self.next_valid = torch.zeros(size, ACTIONS, dtype=torch.bool)  # all False after the end
        self.size, self.added = size, 0

    def add(self, state, action, reward, next_state, next_valid):
        i = self.added % self.size  # when it is full, the oldest step is replaced
        self.state[i], self.next_state[i] = torch.from_numpy(state), torch.from_numpy(next_state)
        self.action[i], self.reward[i] = action, reward
        self.next_valid[i] = torch.from_numpy(next_valid)
        self.added += 1

    def sample(self, count, random):
        i = torch.from_numpy(random.integers(min(self.added, self.size), size=count))
        return self.state[i], self.action[i], self.reward[i], self.next_state[i], self.next_valid[i]


@torch.no_grad()
def learning_target(network, target, reward, next_state, next_valid):
    """This step's reward, plus the value of the best action after it. After the end nothing comes.

    The network picks that action and the target network says what it is worth (Double DQN, van
    Hasselt et al., 2016). With one network for both, lucky errors make opening tiles look too good.
    """
    best = mask(network(next_state), next_valid).argmax(dim=1, keepdim=True)
    value = target(next_state).gather(1, best)[:, 0]
    return reward + torch.where(next_valid.any(dim=1), value, 0.0)


class Agent:
    """A trained policy. It sees only the observation and the mask, like the rules in baselines.py."""

    def __init__(self, network):
        self.network = network.eval()

    @torch.inference_mode()
    def __call__(self, observation, valid):
        values = self.network(torch.from_numpy(flatten(observation)))
        return int(mask(values, torch.from_numpy(valid)).argmax())


def train_agent(boards, seed, allow_refer, rewards=Rewards(), budget=BUDGET, settings=Settings()):
    """Train on these boards. The last weights are kept, so no other boards influence the training.

    Every episode shows one board in a random view. Before a board comes again, all others have
    had their turn, so defects are as rare as in the split.
    """
    torch.manual_seed(seed)
    random = np.random.default_rng(seed)
    env = InspectionEnv(boards, budget, rewards=rewards, allow_refer=allow_refer)
    inputs = len(flatten(env.reset(0)))
    network, target = make_network(inputs, settings.hidden), make_network(inputs, settings.hidden)
    target.load_state_dict(network.state_dict())
    optimiser = torch.optim.AdamW(network.parameters(), lr=settings.learning_rate,
                                  weight_decay=settings.weight_decay)
    # Not the Huber loss, which is common for DQNs: it would play down the rare reward of -100
    loss_fn = nn.MSELoss()
    replay, order = Replay(settings.replay_size, inputs), []

    for episode in range(settings.episodes):
        progress = episode / settings.episodes
        explore = max(settings.explore_end, 1 - (1 - settings.explore_end) * progress / settings.explore_until)
        for group in optimiser.param_groups:
            group["lr"] = settings.learning_rate * (1 - progress)
        if not order:
            order = random.permutation(len(boards)).tolist()
        state, valid = flatten(env.reset(order.pop(), view=int(random.integers(VIEWS)))), env.valid()

        while not env.done:
            if random.random() < explore:
                action = int(random.choice(np.flatnonzero(valid)))
            else:
                with torch.inference_mode():
                    action = int(mask(network(torch.from_numpy(state)), torch.from_numpy(valid)).argmax())
            observation, reward, _, _ = env.step(action)
            next_state, next_valid = flatten(observation), env.valid()
            replay.add(state, action, reward * settings.reward_scale, next_state, next_valid)
            state, valid = next_state, next_valid
            if replay.added < settings.warm_up or replay.added % settings.learn_every:
                continue

            states, actions, gained, next_states, next_valids = replay.sample(settings.batch_size, random)
            predicted = network(states).gather(1, actions[:, None])[:, 0]
            loss = loss_fn(predicted, learning_target(network, target, gained, next_states, next_valids))
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            with torch.no_grad():
                for slow, fast in zip(target.parameters(), network.parameters()):
                    slow.lerp_(fast, settings.target_speed)
    # the target network is an average over many updates, so its predictions are steadier
    return Agent(target)


# ---- saving and loading ----

def save_agent(agent, kind, seed, folder=OUT):
    folder = Path(folder) / "agents"
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(agent.network.state_dict(), folder / f"{kind}_seed{seed}.pt")


def load_agent(kind, seed, folder=OUT):
    """An agent that was trained on all training boards. kind is "no_refer" or "refer"."""
    weights = torch.load(Path(folder) / "agents" / f"{kind}_seed{seed}.pt", weights_only=True)
    hidden, inputs = weights["0.weight"].shape
    network = make_network(inputs, hidden)
    network.load_state_dict(weights)
    return Agent(network)


# ---- splitting and grading ----

def choose_boards(boards, rows):
    """Only these boards, in all 4 views."""
    return Boards(**{f.name: getattr(boards, f.name) if f.name == "threshold" else getattr(boards, f.name)[rows]
                     for f in fields(Boards)})


def split_parts(boards):
    """The 5 parts of score_boards.py. All views of a board, and near-duplicates, stay together."""
    group = pd.read_csv(SPLIT_CSV).set_index("image").loc[boards.images, "group"].to_numpy()
    folds = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=0)
    parts = [part for _, part in folds.split(np.zeros(len(boards)), boards.labels, group)]
    assert sum(len(np.unique(group[part])) for part in parts) == len(np.unique(group)), "a group is divided"
    return parts


class CutoffRule:
    """Tile 4, then the pin side, with cutoffs for the highest score so far. No reinforcement learning.

    pass_below: PASS after the first tile if its score is lower. 0 = always open the second tile.
    fail_from: FAIL from this score.
    refer_from: REFER after two tiles from this score, if the score is below fail_from.
    """

    def __init__(self, pass_below, fail_from, refer_from=None):
        self.pass_below, self.fail_from, self.refer_from = pass_below, fail_from, refer_from

    def __call__(self, observation, valid):
        opened, highest = int(observation["opened"].sum()), observation["highest_score"]
        if opened == 0:
            return 4
        if highest >= self.fail_from:
            return FAIL
        if opened == 1 and highest >= self.pass_below:
            return centre_then_pins(observation["overview"])[1]
        if opened == 2 and self.refer_from is not None and highest >= self.refer_from:
            return REFER
        return PASS


def fit_rule(boards, allow_refer, stop_early, rewards=Rewards(), steps=200):
    """The CutoffRule that earns the most on these boards, in all 4 views.

    The DQN learns its own cutoffs from the rewards. This gives the simple rule the same chance.
    """
    rows, views = np.indices(boards.scores.shape[:2]).reshape(2, -1)
    down = boards.pins_down[rows] != (views & 2).astype(bool)
    first = boards.scores[rows, views, 4]
    order = np.argsort(first)
    rows, views, down, first = rows[order], views[order], down[order], first[order]
    highest = np.maximum(first, boards.scores[rows, views, np.where(down, 7, 1)])
    defective = boards.labels[rows] == 1
    passed = np.where(defective, rewards.missed_defect, rewards.correct)
    failed = np.where(defective, rewards.correct, rewards.false_reject)

    # scores to try as cutoff: all of them, or evenly spread ones if there are many
    values = np.unique(highest)
    if len(values) > steps:
        values = np.unique(np.quantile(highest, np.linspace(0, 1, steps), method="nearest"))
    values = [*values.tolist(), 2.0]  # 2 = never
    starts = np.append(True, first[1:] > first[:-1])  # boards with equal scores go together
    best, chosen = -np.inf, None
    for fail_from in values:
        for refer_from in ([v for v in values if v <= fail_from] if allow_refer else [None]):
            second = passed if refer_from is None else np.where(highest >= refer_from, rewards.refer, passed)
            second = np.where(highest >= fail_from, failed, second) + rewards.tile
            stops = first >= fail_from
            open_two = np.where(stops, failed, second)
            if not stop_early:
                total, n = open_two.sum(), 0
            else:  # gain[n]: what it adds to pass the n boards with the lowest first score
                gain = np.append(0.0, np.cumsum(np.where(stops, 0, passed - second)))
                gain[:-1][~starts] = -np.inf
                n = int(np.argmax(gain))
                total = open_two.sum() + gain[n]
            if total > best:
                pass_below = 0.0 if n == 0 else float(first[n]) if n < len(first) else 2.0
                best, chosen = total, (pass_below, fail_from, refer_from)
    return chosen


class Recorder:
    """Passes on the policy's choices and remembers them."""

    def __init__(self, policy):
        self.policy, self.episodes = policy, []

    def __call__(self, observation, valid):
        action = self.policy(observation, valid)
        if not observation["opened"].any():
            self.episodes.append([])
        self.episodes[-1].append(action)
        return action


def grade(policy, boards, allow_refer, rewards=Rewards(), budget=BUDGET):
    """One row per board, as photographed (view 0), with everything the policy did."""
    recorder = Recorder(policy)
    env = InspectionEnv(boards, budget, rewards=rewards, allow_refer=allow_refer)
    episodes = play(env, len(boards), recorder)
    episodes.insert(0, "image", boards.images)
    episodes["opened"] = [" ".join(str(a) for a in done if a < TILES) for done in recorder.episodes]
    # the environment decides when the last tile of the budget is opened
    episodes["decision"] = [NAMES[done[-1]] if done[-1] >= TILES else "fallback" for done in recorder.episodes]
    return episodes


def run_job(job):
    """Train and grade one agent. fold None: train on all training boards, grade on val."""
    torch.set_num_threads(1)  # the network is tiny, so one core per agent is fastest
    kind, seed, fold, settings, out = job
    boards = load_boards("train")
    if fold is None:
        seen, graded, name = boards, load_boards("val"), "val"
    else:
        part = split_parts(boards)[fold]
        seen = choose_boards(boards, np.setdiff1d(np.arange(len(boards)), part))
        graded, name = choose_boards(boards, part), "train"
        assert not set(seen.images) & set(graded.images)
    start = time.perf_counter()
    agent = train_agent(seen, seed, KINDS[kind], settings=settings)
    seconds = time.perf_counter() - start
    if fold is None:
        save_agent(agent, kind, seed, out)
    episodes = grade(agent, graded, KINDS[kind])
    episodes.insert(0, "seed", seed)
    episodes.insert(0, "policy", f"DQN, {kind}")
    episodes.insert(0, "boards", name)
    return seconds, episodes


def grade_rules():
    """The strongest rules, one row per board, on the same boards."""
    train, val = load_boards("train"), load_boards("val")
    threshold, results = float(train.threshold), []

    def add(split, name, rule, boards, allow_refer=False):
        episodes = grade(rule, boards, allow_refer)
        episodes.insert(0, "seed", -1)  # a rule has no seed
        episodes.insert(0, "policy", name)
        episodes.insert(0, "boards", split)
        results.append(episodes)

    cutoffs, parts = {}, split_parts(train)
    for split, boards in (("train", train), ("val", val)):
        add(split, "rule: tile 4, then 7", Rule(fixed(4, 7), threshold), boards)
        add(split, "rule: tile 4, then pin side", Rule(centre_then_pins, threshold), boards)
        for kind, allow_refer in KINDS.items():
            for name, stop_early in ((f"rule: own cutoffs, {kind}", False), (f"rule: may stop early, {kind}", True)):
                if split == "val":
                    cutoffs[name] = fit_rule(train, allow_refer, stop_early)
                    add(split, name, CutoffRule(*cutoffs[name]), val, allow_refer)
                    continue
                for part in parts:  # the cutoffs, like the DQN, must not come from the boards that are graded
                    rest = choose_boards(train, np.setdiff1d(np.arange(len(train)), part))
                    add(split, name, CutoffRule(*fit_rule(rest, allow_refer, stop_early)),
                        choose_boards(train, part), allow_refer)
    return pd.concat(results), cutoffs


def make_table(episodes):
    """One row per policy and seed."""
    times, rows = load_times(), []
    for (split, policy, seed), rows_of in episodes.groupby(["boards", "policy", "seed"], sort=False):
        row = {"boards": split, "policy": policy, "seed": seed, "tiles_opened": rows_of["tiles"].mean(),
               **summarise(rows_of)}
        rows.append(add_times(row, times, tiles=row["tiles_opened"]))
    return pd.DataFrame(rows)


def reward_difference(episodes, split, policy, rule, repeats=10000):
    """Mean reward of the DQN minus the rule, with a 95% interval over which boards were photographed."""
    rows = episodes[episodes["boards"] == split]
    mean = lambda name: rows[rows["policy"] == name].groupby("image")["reward"].mean()  # over the seeds
    first, second = mean(policy), mean(rule)
    assert first.index.equals(second.index)
    difference = (first - second).to_numpy()
    random = np.random.default_rng(0)
    means = [difference[random.integers(len(difference), size=len(difference))].mean() for _ in range(repeats)]
    return difference.mean(), *np.quantile(means, [0.025, 0.975])


def decision_time(agent, boards, repeats=2000):
    """Median milliseconds the network itself needs for one choice, on this computer's CPU."""
    env = InspectionEnv(boards)
    observation, valid, taken = env.reset(0), env.valid(), []
    for _ in range(repeats):
        start = time.perf_counter()
        agent(observation, valid)
        taken.append((time.perf_counter() - start) * 1000)
    return float(np.median(taken))


def train_all(out, settings, workers):
    """Train every agent and save what it did. No seed is chosen: all of them count."""
    jobs = [(kind, seed, fold, settings, str(out)) for kind in KINDS for seed in SEEDS
            for fold in (*range(FOLDS), None)]
    results, seconds = [], []
    with ProcessPoolExecutor(workers) as pool:
        for done, (took, episodes) in enumerate(pool.map(run_job, jobs), 1):
            results.append(episodes)
            seconds.append(took)
            if done % 6 == 0:
                print(f"{done} of {len(jobs)} agents trained, {np.mean(seconds):.0f} s each", flush=True)
    pd.concat(results).to_csv(out / "episodes.csv", index=False)
    (out / "config.json").write_text(json.dumps({
        "task": "07-D DQN inspection policy", "seeds": SEEDS, "budget": BUDGET, "overview": "pins",
        "rewards": asdict(Rewards()), "settings": asdict(settings),
        "trained_on": "all training boards, random views, scores from models that have not seen them",
        "chosen_on_val": "nothing by this task, but the threshold of the tile scorer was",
        "seconds_per_agent": round(float(np.mean(seconds)), 1),
        "ms_per_choice_cpu": round(decision_time(load_agent("no_refer", 0, out), load_boards("val")), 3),
        "torch": torch.__version__}, indent=2) + "\n")


def make_tables(out):
    """Grade the rules and compare them with the trained agents. No training, so this is quick."""
    episodes = pd.read_csv(out / "episodes.csv", dtype={"opened": str}, keep_default_na=False)
    agents = episodes[episodes["policy"].str.startswith("DQN")]
    rules, cutoffs = grade_rules()
    episodes = pd.concat([rules, agents], ignore_index=True)
    counts = episodes.groupby(["boards", "policy", "seed"])["image"].nunique()
    for split in ("train", "val"):
        assert (counts[split] == len(load_boards(split))).all(), "a board is missing"
    episodes.to_csv(out / "episodes.csv", index=False)
    make_table(episodes).to_csv(out / "results.csv", index=False, float_format="%.4f")
    (out / "rule_cutoffs.json").write_text(json.dumps(
        {name: dict(zip(("pass_below", "fail_from", "refer_from"), values)) for name, values in cutoffs.items()},
        indent=2) + "\n")

    pairs = [(f"DQN, {kind}", rule) for kind in KINDS
             for rule in ("rule: tile 4, then pin side", f"rule: own cutoffs, {kind}", f"rule: may stop early, {kind}")]
    pd.DataFrame([{"boards": split, "policy": policy, "compared_with": rule,
                   **dict(zip(("reward_difference", "low", "high"),
                              reward_difference(episodes, split, policy, rule)))}
                  for split in ("train", "val") for policy, rule in pairs]
                 ).to_csv(out / "differences.csv", index=False, float_format="%.4f")
    show(out)


def show(out):
    """Print the saved results."""
    table, episodes = pd.read_csv(out / "results.csv"), pd.read_csv(out / "episodes.csv", dtype={"opened": str})
    names = {"defects_found": "found", "defects_missed": "missed", "defects_referred": "referred",
             "good_rejected": "good_rejected", "good_referred": "good_referred", "tiles_opened": "tiles",
             "scoring_ms_t4": "scoring_ms", "total_ms_t4": "total_ms", "mean_reward": "reward"}
    titles = {"train": "TRAINING boards in 5 parts, each graded by agents and rules that have not seen it",
              "val": "VALIDATION boards. The scorer's threshold was chosen on them, so they look too good"}
    batch = pd.read_csv(BASELINES / "baseline_table.csv")
    batch = batch[batch["rule"].str.contains("one batch|v1.0")].rename(columns={"rule": "policy"})
    for split, title in titles.items():
        rows = pd.concat([batch[batch["boards"] == split], table[table["boards"] == split]])
        print(f"\n{title}\n{rows['defective_boards'].iloc[0]:.0f} defective and {rows['good_boards'].iloc[0]:.0f} "
              "good boards, mean over the seeds, time per board on a Tesla T4")
        by_policy = rows.groupby("policy", sort=False)[list(names)]
        print(by_policy.mean().rename(columns=names).round(2).to_string(na_rep="-"))
        dqn = rows[rows["policy"].str.startswith("DQN")]
        print("\neach seed")
        print(dqn[["policy", "seed", *names]].drop(columns=["scoring_ms_t4", "total_ms_t4"]).rename(columns=names)
              .round(2).to_string(index=False))
    print("\ntile orders of the DQN, share of the boards in %")
    dqn = episodes[episodes["policy"].str.startswith("DQN")].fillna({"opened": "none"})
    share = dqn.groupby(["boards", "policy"])["opened"].value_counts(normalize=True).mul(100).round(1)
    print(share[share >= 2].to_string())
    print("\nmean reward of the DQN minus the rule, with a 95% interval")
    print(pd.read_csv(out / "differences.csv").round(2).to_string(index=False))
    print(f"\nsaved in {out}. The test split was not used.")


# ---- checks ----

def made_up_boards(count, seed):
    """Boards with a known best policy: only the tile at the pins shows a defect, and clearly."""
    random = np.random.default_rng(seed)
    labels = (np.arange(count) % 4 == 0).astype(int)
    down = random.random(count) < 0.5
    scores = random.uniform(0, 0.3, (count, VIEWS, TILES)).astype(np.float32)
    for view in range(VIEWS):
        pin_tile = np.where(down != bool(view & 2), 7, 1)
        scores[np.arange(count), view, pin_tile] += 0.65 * labels
    return Boards(images=np.arange(count).astype(str), labels=labels, tile_labels=np.zeros((count, TILES), int),
                  thumbnails=np.zeros((count, *THUMBNAIL), np.uint8), pins_down=down, scores=scores, threshold=0.5)


def check():
    # the target: reward plus the best allowed next value, and only the reward after the end
    class Fixed(nn.Module):
        def forward(self, states):
            return torch.arange(ACTIONS).float().repeat(len(states), 1)
    valid = torch.ones(2, ACTIONS, dtype=torch.bool)
    valid[0, [REFER, FAIL]] = False
    valid[1] = False
    targets = learning_target(Fixed(), Fixed(), torch.tensor([-1.0, 10.0]), torch.zeros(2, 3), valid)
    assert targets.tolist() == [PASS - 1, 10]

    replay = Replay(3, 2)
    for step in range(5):
        replay.add(np.full(2, step, np.float32), step, step, np.zeros(2, np.float32), np.zeros(ACTIONS, bool))
    assert sorted(replay.action.tolist()) == [2, 3, 4], "the replay buffer must drop the oldest steps"

    # a network never chooses a masked action, whatever its weights are
    random = np.random.default_rng(0)
    boards = made_up_boards(400, seed=0)
    for seed in range(20):
        torch.manual_seed(seed)
        env, agent = InspectionEnv(boards, budget=9, allow_refer=False), Agent(make_network(22, 16))
        observation = env.reset(int(random.integers(len(boards))))
        while not env.done:
            action = agent(observation, env.valid())
            assert env.valid()[action]
            observation, _, _, _ = env.step(action)
    print("TARGET, REPLAY BUFFER AND MASK OK")

    # the cutoffs: the fast search must earn the same as playing with every set of cutoffs
    noisy = (random.uniform(0, 0.6, (20, VIEWS, TILES)) + 0.3 * boards.labels[:20, None, None]).round(1)
    few = replace(choose_boards(boards, np.arange(20)), scores=noisy.astype(np.float32))
    # play() uses view 0, so turn every view into a board of its own
    single = replace(choose_boards(few, np.repeat(np.arange(20), VIEWS)),
                     scores=np.repeat(few.scores.reshape(-1, 1, TILES), VIEWS, axis=1),
                     pins_down=(few.pins_down[:, None] != np.array([False, False, True, True])).ravel())
    values = [*np.unique(few.scores).tolist(), 2.0]
    for allow_refer in (False, True):
        env = InspectionEnv(single, BUDGET, allow_refer=allow_refer)
        earned = lambda *cutoffs: play(env, len(single), CutoffRule(*cutoffs))["reward"].mean()
        for stop_early in (False, True):
            best = max(earned(p, f, r) for f in values for p in (values if stop_early else [0.0])
                       for r in ([v for v in values if v <= f] if allow_refer else [None]))
            assert abs(earned(*fit_rule(few, allow_refer, stop_early)) - best) < 1e-6
    print("CUTOFFS OF THE RULES OK")

    # learning: open the tile at the pins, then decide. This gives 10 - 1 = 9 on every board.
    torch.set_num_threads(1)
    # Tile 7, then 1, without looking at the pins, gives about 8.1.
    agent = train_agent(boards, 0, allow_refer=False)
    results = grade(agent, made_up_boards(200, seed=1), allow_refer=False)
    print(f"made-up boards: mean reward {results['reward'].mean():.2f}, the best possible is 9.00")
    assert results["reward"].mean() > 8.5

    # the saved agent is the same agent
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        save_agent(agent, "no_refer", 0, folder)
        again = grade(load_agent("no_refer", 0, folder), made_up_boards(200, seed=1), allow_refer=False)
    assert again.equals(results)
    print("ALL CHECKS PASSED")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("step", choices=("check", "train", "tables"))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--workers", type=int, help="agents trained at the same time, default: one per core")
    args = parser.parse_args()
    out = Path(args.out)
    if args.step == "check":
        check()
    elif args.step == "tables":
        make_tables(out)
    else:
        if out.exists():
            raise SystemExit(f"{out} already exists, so nothing was trained or changed.")
        out.mkdir(parents=True)
        train_all(out, Settings(), args.workers)
        make_tables(out)


if __name__ == "__main__":
    main()
