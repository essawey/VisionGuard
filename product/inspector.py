import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image, ImageFilter

from config import DETECTOR_DIR, LIGHT_MAX, LIGHT_MIN, TEAM_DIR, UNET_DIR

# The team's own code, used without changes
sys.path.append(TEAM_DIR)

MODELS = {}

def load_models():
    from localise_model import MaskUNet
    from visionguard_model import load_model

    # Detector v2.0: the only model that decides
    detector, detector_config = load_model(DETECTOR_DIR, device="cpu")

    # U-Net: only shows where the defect may be
    with open(os.path.join(UNET_DIR, "config.json")) as f:
        unet_config = json.load(f)
    unet = MaskUNet(pretrained=False)
    weights = torch.load(os.path.join(UNET_DIR, "model.pt"), map_location="cpu", weights_only=True)
    unet.load_state_dict(weights)

    MODELS["detector"] = detector
    MODELS["detector_config"] = detector_config
    MODELS["unet"] = unet.eval()
    MODELS["unet_config"] = unet_config
    print(f"Models are ready. Detector version: {detector_config['version']}")

def prepare(image, size):
    # Same resize as in training. The normalisation is inside the models
    resized = image.convert("RGB").resize((size, size), Image.BILINEAR)
    x = torch.from_numpy(np.array(resized)).permute(2, 0, 1).float() / 255
    return x.unsqueeze(0)

def find_defect(x):
    from localise_model import to_masks

    pixels = MODELS["unet"](x)[0].numpy()
    return to_masks(pixels, MODELS["unet_config"]["mask_threshold"])[0]

def check_light(light):
    if light < LIGHT_MIN:
        return "The photo is too dark"
    if light > LIGHT_MAX:
        return "The photo is too bright"
    return None

def draw_overlay(image, mask):
    # Red outline around the marked area, on the full-size photo
    image = image.convert("RGB")
    mask = Image.fromarray(mask.astype(np.uint8) * 255).resize(image.size, Image.NEAREST)
    width = max(3, min(image.size) // 200 * 2 + 1)
    # MaxFilter is slow for large sizes, so the outline is made in small steps
    outline = mask
    for _ in range(width // 2):
        outline = outline.filter(ImageFilter.MaxFilter(3))
    outline = Image.fromarray(np.array(outline) - np.array(mask))
    image.paste((255, 0, 0), mask=outline)
    return image

def inspect_board(image):
    from visionguard_model import decide

    config = MODELS["detector_config"]
    start = time.perf_counter()
    with torch.inference_mode():
        x = prepare(image, config["image_size"])
        score = MODELS["detector"](x)[0].item()
        mask = find_defect(x)
    light = x.mean().item()
    light_problem = check_light(light)
    model_decision = decide(score, config)
    overlay = draw_overlay(image, mask)
    processing_ms = (time.perf_counter() - start) * 1000

    result = {
        "model_version": config["version"],
        "score": score,
        "refer_low": config["refer_low"],
        "refer_high": config["refer_high"],
        "light": light,
        "model_decision": model_decision,
        # A photo with bad light always goes to a person
        "decision": "REFER" if light_problem else model_decision,
        "light_problem": light_problem,
        "area_marked": bool(mask.any()),
        "processing_ms": round(processing_ms, 1),
    }
    return result, overlay
