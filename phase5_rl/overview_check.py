"""How much the overview alone gives away, before any tile is opened (Task 07-B).

Usage, from the repository folder, after score_boards.py:
    python -m phase5_rl.overview_check

A small classifier learns from the overviews of the training boards and guesses which validation
boards are defective. It never sees a tile. An AUROC near 0.5 means that the overview gives
nothing away. A high value is a warning: these pictures are far too small to show most defects.
"""
import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from phase5_rl.env import BOARDS, VIEWS, InspectionEnv, load_boards


def overviews(env, count, views):
    """The overview of every board in these views, one row each."""
    return np.array([env.reset(board, view)["overview"].ravel() for view in views for board in range(count)])


def main():
    train, val = load_boards("train"), load_boards("val")
    rows = []
    for overview in ("photo", "pins"):
        for name, views in (("as photographed", [0]), ("all 4 views", range(VIEWS))):
            x = overviews(InspectionEnv(train, overview=overview), len(train), views)
            y = np.tile(train.labels, len(views)) - train.labels.mean()
            model = make_pipeline(StandardScaler(), KernelRidge(kernel="rbf", gamma=0.3 / x.shape[1]))
            guess = model.fit(x, y).predict(overviews(InspectionEnv(val, overview=overview), len(val), [0]))
            guess = guess.round(6)  # equal overviews must get equal guesses
            rows.append({"overview": overview, "trained on": name, "val_auroc": roc_auc_score(val.labels, guess),
                         "val_pr_auc": average_precision_score(val.labels, guess)})
    result = pd.DataFrame(rows)
    result.to_csv(f"{BOARDS}/overview_check.csv", index=False)
    print(result.round(3).to_string(index=False))
    print(f"for comparison, guessing gives AUROC 0.5 and PR-AUC {val.labels.mean():.3f}")


if __name__ == "__main__":
    main()
