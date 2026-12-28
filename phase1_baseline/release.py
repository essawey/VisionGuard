"""Save and load a released model in the CONTRACT.md format.

Load v1.0, from the repository folder:
    from phase1_baseline.release import load_release
    model, config = load_release("models/v1.0")
    is_defect = model(images) >= config["threshold"]
"""
import hashlib
import json
import shutil
from pathlib import Path

import torch

from phase1_baseline.models import build_model


def file_hash(path):
    """Fingerprint of a file. It changes if even one byte of the file changes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_release(folder, weights, config, metrics):
    """Copy the weights and write config.json and metrics.json. Never overwrites a release."""
    folder = Path(folder)
    folder.mkdir(parents=True)  # stops with an error if the release already exists
    shutil.copyfile(weights, folder / "model.pt")
    config = {**config, "model_sha256": file_hash(folder / "model.pt")}
    (folder / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (folder / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def load_release(folder, device="cpu"):
    """Return the model, ready to use, and its config. Stops if the weights were changed."""
    folder = Path(folder)
    config = json.loads((folder / "config.json").read_text())
    if file_hash(folder / "model.pt") != config["model_sha256"]:
        raise ValueError(f"{folder / 'model.pt'} is not the file that was released")
    model = build_model(config["arm"])
    model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), config
