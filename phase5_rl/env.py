"""The inspection environment for reinforcement learning (Task 07-B).

One episode is one board. The policy gets a cheap overview and may open tiles one by one.
Then it passes the board, fails it or refers it to a person. Whether the board really is
defective stays hidden until the episode has ended.

    from phase5_rl.env import InspectionEnv, load_boards
    env = InspectionEnv(load_boards("train"), budget=3)
    observation = env.reset(board=0, view=2)
    while not env.done:
        action = policy(observation, env.valid())
        observation, reward, done, info = env.step(action)

Actions 0 to 8 open that tile, 9 = PASS, 10 = FAIL, 11 = REFER.
Run the checks with: python -m phase5_rl.env
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from phase5_rl.tiles import TILES

PASS, FAIL, REFER = TILES, TILES + 1, TILES + 2
ACTIONS = TILES + 3
NAMES = [f"open tile {t}" for t in range(TILES)] + ["PASS", "FAIL", "REFER"]
BOARDS = "phase5_rl/boards"
THUMBNAIL = (24, 32)  # rows and columns
VIEWS = 4  # 0 = as photographed, 1 = mirrored left-right, 2 = mirrored top-bottom, 3 = both


@dataclass(frozen=True)
class Rewards:
    """The example values from the project brief. They are assumptions, not measured costs.

    For the sensitivity analysis, change one with Rewards(missed_defect=-50).
    """
    tile: float = -1
    correct: float = 10
    missed_defect: float = -100
    false_reject: float = -20
    refer: float = -5


@dataclass(frozen=True)
class Boards:
    """Everything the environment knows about the boards of one split. Made by score_boards.py.

    Only the environment may read this. A policy gets the output of observe() and nothing else.
    """
    images: np.ndarray       # [boards], file names
    labels: np.ndarray       # [boards], 1 = defective
    tile_labels: np.ndarray  # [boards, 9], from the masks, in view 0. Only for analysis.
    thumbnails: np.ndarray   # [boards, 24, 32], whole numbers from 0 to 255, in view 0
    pins_down: np.ndarray    # [boards], True if the pins point down in view 0
    scores: np.ndarray       # [boards, 4 views, 9 tiles]
    threshold: float         # a tile with this score or more counts as a defect

    def __len__(self):
        return len(self.labels)


def load_boards(split, folder=BOARDS):
    with np.load(Path(folder) / f"{split}.npz") as saved:
        return Boards(**{name: saved[name] for name in saved.files})


def turn(picture, view):
    """The small photo as it looks in this view."""
    if view & 1:
        picture = picture[:, ::-1]
    if view & 2:
        picture = picture[::-1]
    return picture


class InspectionEnv:
    """Lets a policy inspect one board at a time.

    budget: how many tiles may be opened. All tiles are equally large, so they cost the same.
    overview: what the policy sees before it opens a tile.
        "pins": only whether the pins point up or down. This helps to choose a tile.
        "photo": the photo in grey, 24 x 32 pixels. Do not train a policy on this: the light in
        the photo gives most defective boards away, see README.md.
    fallback: who decides when the budget is used up. The policy has no say then.
        "threshold": FAIL if an opened tile scores at or above the threshold, otherwise PASS.
        "refer": a person decides.
    allow_refer: whether the policy itself may choose REFER.
    """

    def __init__(self, boards, budget=3, overview="pins", rewards=Rewards(), fallback="threshold",
                 allow_refer=True):
        if not 1 <= budget <= TILES:
            raise ValueError(f"budget must be from 1 to {TILES}, got {budget}")
        if overview not in ("pins", "photo"):
            raise ValueError(f"unknown overview: {overview}")
        if fallback not in ("threshold", "refer"):
            raise ValueError(f"unknown fallback: {fallback}")
        self.budget, self.overview, self.rewards = budget, overview, rewards
        self.fallback, self.allow_refer = fallback, allow_refer
        self._boards = boards
        self.done = True  # reset() starts the first episode

    def reset(self, board, view=0):
        """Start an episode. Use a random view (0 to 3) in training and view 0 for results.

        In the photos, most defective boards have the pins down and most good boards have them
        up. With random views every board is seen equally often in both directions, so the
        policy cannot learn the direction as a shortcut.
        """
        if not 0 <= view < VIEWS:
            raise ValueError(f"view must be from 0 to {VIEWS - 1}, got {view}")
        self._label = int(self._boards.labels[board])
        self._scores = self._boards.scores[board, view]
        if self.overview == "photo":
            self._overview = turn(self._boards.thumbnails[board], view).astype(np.float32) / 255
        else:
            down = bool(self._boards.pins_down[board]) != bool(view & 2)
            self._overview = np.array([not down, down], dtype=np.float32)
        self._opened = []
        self.done = False
        return self.observe()

    def observe(self):
        """All that the policy may know. It never holds the label, the file name or a hidden score."""
        opened = np.zeros(TILES, dtype=np.float32)
        opened[self._opened] = 1
        scores = np.where(opened == 1, self._scores, 0).astype(np.float32)
        return {
            "overview": self._overview.copy(),       # [pins up, pins down], or the grey photo
            "opened": opened,
            "scores": scores,                    # 0 for a tile that is not open
            "highest_score": float(scores.max()),  # the evidence so far, 0 before the first tile
            "budget_left": self.budget - len(self._opened),
        }

    def valid(self):
        """Which of the 12 actions are allowed now, as True or False. All False after the end."""
        allowed = np.zeros(ACTIONS, dtype=bool)
        if not self.done:
            allowed[:] = True
            allowed[self._opened] = False
            allowed[REFER] = self.allow_refer
        return allowed

    def step(self, action):
        """Do one action. Returns observation, reward, done and info.

        info stays empty until the episode has ended. Then it says what was decided and whether
        that was right, so it is for results and must not be given to the policy.
        """
        if self.done:
            raise RuntimeError("the episode has ended, call reset() first")
        if not (0 <= action < ACTIONS and self.valid()[action]):
            raise ValueError(f"action {action} is not allowed now, see valid()")
        if action < TILES:
            self._opened.append(int(action))
            if len(self._opened) < self.budget:
                return self.observe(), self.rewards.tile, False, {}
            decision, reward = self._fall_back(), self.rewards.tile
        else:
            decision, reward = action, 0
        self.done = True
        outcome = self._outcome(decision)
        info = {
            "decision": NAMES[decision], "outcome": outcome, "label": self._label,
            "decided_by": "fallback" if action < TILES else "policy", "opened": tuple(self._opened),
        }
        return self.observe(), reward + getattr(self.rewards, outcome), True, info

    def _fall_back(self):
        if self.fallback == "refer":
            return REFER
        return FAIL if self._scores[self._opened].max() >= self._boards.threshold else PASS

    def _outcome(self, decision):
        """The name of the reward that this decision earns."""
        if decision == REFER:
            return "refer"
        if decision == PASS and self._label == 1:
            return "missed_defect"
        if decision == FAIL and self._label == 0:
            return "false_reject"
        return "correct"


def flatten(observation):
    """The observation as one row of numbers from 0 to 1, for a neural network.

    22 numbers with the "pins" overview, 788 with "photo".
    """
    return np.concatenate([
        observation["overview"].ravel(), observation["opened"], observation["scores"],
        [observation["highest_score"], observation["budget_left"] / TILES],
    ]).astype(np.float32)


def check_rules():
    """Check the environment on made-up boards."""
    random = np.random.default_rng(0)
    scores = random.uniform(0, 0.4, (2, VIEWS, TILES)).astype(np.float32)
    scores[0, :, 7] = 0.95  # board 0 is defective and tile 7 shows it
    boards = Boards(images=np.array(["defective", "good"]), labels=np.array([1, 0]),
                    tile_labels=np.zeros((2, TILES), dtype=int),
                    thumbnails=random.integers(0, 256, (2, *THUMBNAIL), dtype=np.uint8),
                    pins_down=np.array([True, False]), scores=scores, threshold=0.5)

    def play(env, board, actions, view=0):
        """The rewards, the last info, and everything the policy saw on the way."""
        seen, rewards, info = [flatten(env.reset(board, view))], [], {}
        for action in actions:
            assert not info, "info was given before the end"
            observation, reward, _, info = env.step(action)
            seen.append(np.append(flatten(observation), env.valid()))
            rewards.append(reward)
        assert env.done
        return rewards, info, seen

    env = InspectionEnv(boards)
    # the example of the brief: tile 3, tile 7, FAIL gives +8, and PASS straight away gives -100
    assert play(env, 0, [3, 7, FAIL])[0] == [-1, -1, 10]
    assert play(env, 0, [PASS])[0] == [-100]
    assert play(env, 1, [PASS])[0] == [10] and play(env, 1, [FAIL])[0] == [-20]
    assert play(env, 0, [REFER])[0] == [-5]
    assert play(InspectionEnv(boards, rewards=Rewards(missed_defect=-50)), 0, [PASS])[0] == [-50]

    # the last tile of the budget ends the episode, and the fallback decides
    rewards, info, _ = play(env, 0, [0, 1, 7])
    assert rewards == [-1, -1, 9] and info["decision"] == "FAIL" and info["decided_by"] == "fallback"
    rewards, info, _ = play(env, 0, [0, 1, 2])
    assert rewards == [-1, -1, -101] and info["outcome"] == "missed_defect"
    rewards, info, _ = play(InspectionEnv(boards, fallback="refer"), 0, [0, 1, 7])
    assert rewards == [-1, -1, -6] and info["decision"] == "REFER"

    # nothing hidden may change what the policy sees: not the label, the file name, the mask,
    # the threshold or the score of a closed tile
    closed = scores.copy()
    closed[:, :, [0, 1, 2, 5, 6, 8]] = 0.99
    secret = Boards(images=boards.images[::-1], labels=1 - boards.labels,
                    tile_labels=1 - boards.tile_labels, thumbnails=boards.thumbnails,
                    pins_down=boards.pins_down, scores=closed, threshold=0.1)
    for overview in ("pins", "photo"):
        for actions in ([3, 7, PASS], [3, 7, 4]):
            for view in range(VIEWS):
                _, _, seen = play(InspectionEnv(boards, overview=overview), 0, actions, view)
                _, _, seen_other = play(InspectionEnv(secret, overview=overview), 0, actions, view)
                assert all(np.array_equal(a, b) for a, b in zip(seen, seen_other)), "hidden data leaks"

    # over the 4 views, a defective and a good board show the same directions
    directions = [[env.reset(board, view)["overview"].tolist() for view in range(VIEWS)] for board in (0, 1)]
    assert directions[0] == [[0, 1], [0, 1], [1, 0], [1, 0]] and sorted(directions[0]) == sorted(directions[1])

    # an opened tile cannot be opened again, and nothing is allowed after the end
    observation = env.reset(1)
    assert env.valid().all() and len(flatten(observation)) == 22
    assert len(flatten(InspectionEnv(boards, overview="photo").reset(1))) == 788
    observation["overview"][:] = 0  # a policy cannot damage the environment
    assert env.observe()["overview"].any()
    env.step(4)
    assert np.flatnonzero(~env.valid()).tolist() == [4]
    env.step(PASS)
    assert not env.valid().any()
    env.reset(1)
    env.step(4)
    for action in (4, -1, ACTIONS):
        try:
            env.step(action)
        except ValueError:
            continue
        raise AssertionError(f"action {action} was accepted")
    no_refer = InspectionEnv(boards, allow_refer=False)
    no_refer.reset(0)
    assert np.flatnonzero(~no_refer.valid()).tolist() == [REFER]


def check_boards():
    """Open all 9 tiles of the real boards. This must give the same result as Task 07-A."""
    for split in ("train", "val"):
        boards = load_boards(split)
        env = InspectionEnv(boards, budget=TILES)
        found = rejected = 0
        for board in range(len(boards)):
            env.reset(board)
            for tile in range(TILES):
                _, _, _, info = env.step(tile)
            found += info["decision"] == "FAIL" and info["label"] == 1
            rejected += info["outcome"] == "false_reject"
        defective = int(boards.labels.sum())
        print(f"{split}, all 9 tiles opened: {found} of {defective} defects found, "
              f"{rejected} of {len(boards) - defective} good boards rejected")


def show_episode():
    """One defective validation board, inspected in a fixed order. This is not a trained policy."""
    boards = load_boards("val")
    env = InspectionEnv(boards)
    board = int(np.flatnonzero(boards.labels)[0])
    env.reset(board)
    print(f"\nexample episode, {boards.images[board]}, budget {env.budget} tiles")
    total = 0
    for action in (4, 7, FAIL):
        observation, reward, _, info = env.step(action)
        total += reward
        print(f"  {NAMES[action]:12} reward {reward:+.0f}   highest score so far "
              f"{observation['highest_score']:.3f}   tiles left {observation['budget_left']}")
    print(f"  {info['outcome']}, total reward {total:+.0f}")


if __name__ == "__main__":
    check_rules()
    print("RULES OK, and nothing hidden reaches the policy")
    if (Path(BOARDS) / "val.npz").exists():
        check_boards()
        show_episode()
        print("ALL CHECKS PASSED")
    else:
        print(f"{BOARDS} is not there yet, so the real boards were not checked. Run score_boards.py first.")
