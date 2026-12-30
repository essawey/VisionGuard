"""Robustness curves, galleries and the table for Aya (Tasks 04-G, 04-H, 04-J).

    python -m phase3_attacks.figures --data-root data
Run attack_suite and heldout first.
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from phase3_attacks.attack_suite import RESULTS
from phase3_attacks.common import TEAM, best_device, load_model, load_photos, run_attack, scores_of
from phase3_attacks.pgd import pgd

FIGURES = RESULTS.parent / "figures"
COLOURS = {"noise": "#8a8a8a", "FGSM": "#e08a00", "PGD-10": "#b3261e"}


def curves(suites):
    models = list(suites["model"].unique())
    fig, axes = plt.subplots(2, len(models), figsize=(4 * len(models), 6.5), sharex=True, sharey=True, squeeze=False)
    for column, model in enumerate(models):
        table = suites[suites["model"] == model]
        clean = table[table["attack"] == "clean"]
        for row, (metric, title) in enumerate((("recall", "Defects found"), ("false_reject_rate", "Good boards rejected"))):
            ax = axes[row][column]
            for attack, colour in COLOURS.items():
                line = pd.concat([clean, table[table["attack"] == attack]])
                # FGSM is wider, so it stays visible when PGD lies on top of it
                ax.plot(line["eps_255"], line[metric], "o-", color=colour, label=attack,
                        linewidth=6 if attack == "FGSM" else 1.8, markersize=9 if attack == "FGSM" else 5,
                        alpha=0.5 if attack == "FGSM" else 1)
            ax.set_ylim(-0.03, 1.03)
            ax.set_xticks([0, 1, 2, 4, 8])
            ax.grid(alpha=0.3)
            ax.set_title(f"{model}: {title.lower()}", fontsize=10)
            if row == 1:
                ax.set_xlabel("Budget (out of 255)")
            if column == 0:
                ax.set_ylabel(title)
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "robustness_curves.png", dpi=150)
    plt.close(fig)


def gallery(name, checkpoint, images, labels, paths, device, budget=4, count=4):
    """Defects that the model finds on the clean photo and misses under PGD."""
    model, config = load_model(checkpoint, device)
    torch.manual_seed(0)
    attacked = run_attack(lambda m, x, y: pgd(m, x, y, budget / 255), model, images, labels, device)
    before, after = scores_of(model, images, device), scores_of(model, attacked, device)
    limit = config["threshold"]
    lost = torch.where((labels == 1) & (before >= limit) & (after < limit))[0][:count]
    fig, axes = plt.subplots(len(lost), 3, figsize=(8, 2.75 * len(lost)), squeeze=False)
    for ax_row, i in zip(axes, lost):
        change = (attacked[i] - images[i]) / (2 * budget / 255) + 0.5  # grey = no change
        for ax, picture, title in zip(ax_row, (images[i], change, attacked[i]), (
                f"{paths[i].split('/')[-1]}: score {before[i]:.2f}, rejected",
                f"change, at most {budget}/255 (amplified)", f"attacked: score {after[i]:.2f}, passed")):
            ax.imshow(picture.clamp(0, 1).permute(1, 2, 0).numpy())
            ax.set_title(title, fontsize=9)
            ax.axis("off")
    fig.suptitle(f"{name}, threshold {limit:.3f}", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGURES / f"gallery_{name}.png", dpi=130)
    plt.close(fig)
    found = (labels == 1) & (before >= limit)
    pd.DataFrame({"image": paths, "label": labels.int(), "score_clean": before, "score_attacked": after,
                  "rejected_clean": before >= limit, "rejected_attacked": after >= limit}
                 ).to_csv(RESULTS / f"boards_{name}_pgd{budget}.csv", index=False)
    print(f"{name}: {int((found & (after < limit)).sum())} of {int(found.sum())} found defects are lost at {budget}/255")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--device", default=best_device())
    args = parser.parse_args()
    FIGURES.mkdir(parents=True, exist_ok=True)

    suites = pd.concat([pd.read_csv(p) for p in sorted(RESULTS.glob("suite_*_test.csv"))])
    heldout = pd.concat([pd.read_csv(p) for p in sorted(RESULTS.glob("heldout_*_test.csv"))])
    curves(suites)
    # one file for the Phase 4 notebook, which reads results/toqa_results.csv
    suites = suites.assign(set="suite", norm="linf", budget=suites["eps_255"]).drop(columns="eps_255")
    pd.concat([suites, heldout.assign(set="held-out")]).to_csv(RESULTS / "toqa_results.csv", index=False)

    images, labels, paths = load_photos("test", args.data_root)
    for name in ("v1.0", "gan_v1.0", "v2.0"):
        gallery(name, TEAM / "models" / name, images, labels, paths, args.device)


if __name__ == "__main__":
    main()
