"""Things that every attack script needs: loading models, photos and metrics."""
import importlib.util
import json
import math
import sys
from pathlib import Path

import torch

# On main the team files are in the repository itself. On the branch toqa they are in team/
TEAM = Path(".") if Path("data.py").exists() else Path("team")
sys.path.insert(0, str(TEAM.resolve()))  # data.py, evaluate.py and phase1_baseline of the team

SPLIT_CSV = TEAM / "splits/pcb1.csv"


def best_device():
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_model(folder, device="cpu"):
    """Load any model that follows CONTRACT.md. Returns the model and its config.

    Three kinds of folders work:
    - the folder has visionguard_model.py with load_model(folder, device), like v2.0
    - config.json has "arm", like v1.0
    - config.json has "own_model", for the two models of this phase
    """
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    if (folder / "visionguard_model.py").exists():
        spec = importlib.util.spec_from_file_location("released_model", folder / "visionguard_model.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        model, config = module.load_model(str(folder), device)
    elif "arm" in config:
        from phase1_baseline.release import load_release
        model, config = load_release(folder, device)
    elif "own_model" in config:
        from phase3_attacks.own_models import build
        model = build(config["own_model"])
        model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    else:
        raise ValueError(f"{folder}: I do not know how to load this model")
    model = model.to(device).eval()
    model.requires_grad_(False)  # the attacks change the image, never the weights
    return model, config


def load_photos(split, data_root):
    """All photos of one split as one tensor in [0, 1], with labels and file names."""
    from data import PCBDataset
    dataset = PCBDataset(SPLIT_CSV, data_root, split)
    items = [dataset[i] for i in range(len(dataset))]
    images = torch.stack([item["image"] for item in items])
    labels = torch.stack([item["label"] for item in items])
    return images, labels, [item["path"] for item in items]


@torch.no_grad()
def scores_of(model, images, device, batch_size=64):
    """Probability of a defect for every image."""
    return torch.cat([model(x.to(device)).float().cpu() for x in images.split(batch_size)])


def run_attack(attack, model, images, labels, device, batch_size=64):
    """Attack all images in batches. `attack` is a function (model, x, y) -> attacked x."""
    out = []
    for x, y in zip(images.split(batch_size), labels.split(batch_size)):
        out.append(attack(model, x.to(device), y.to(device)).cpu())
    return torch.cat(out)


def wilson(k, n, z=1.96):
    """95% interval for a share k / n. It works for small n and for 0 or 100%."""
    share, d = k / n, 1 + z**2 / n
    middle = (share + z**2 / (2 * n)) / d
    half = z * math.sqrt(share * (1 - share) / n + z**2 / (4 * n**2)) / d
    return max(0.0, middle - half), min(1.0, middle + half)


def grade(labels, scores, config):
    """The team metrics at the released threshold, plus the REFER band if the model has one."""
    from evaluate import detection_metrics
    m = detection_metrics(labels.numpy(), scores.numpy(), config["threshold"])
    row = {name: m[name] for name in ("recall", "false_accept_rate", "false_reject_rate", "auroc", "pr_auc")}
    row.update(missed_defects=m["fn"], defects=m["fn"] + m["tp"],
               rejected_good=m["fp"], good=m["fp"] + m["tn"])
    row["recall_low"], row["recall_high"] = wilson(m["tp"], row["defects"])
    if "refer_low" in config:
        low, high, defect = config["refer_low"], config["refer_high"], labels == 1
        row["band_defects_passed"] = int((scores[defect] < low).sum())
        row["band_defects_referred"] = int(((scores[defect] >= low) & (scores[defect] < high)).sum())
        row["band_good_failed"] = int((scores[~defect] >= high).sum())
        row["band_good_referred"] = int(((scores[~defect] >= low) & (scores[~defect] < high)).sum())
    return row
