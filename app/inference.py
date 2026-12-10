import json
import math
from pathlib import Path

import torch
from PIL import Image

from app.preprocessing import preprocess_image
from app.labels import CLASS_NAMES


THRESHOLD_PATH = (
    Path(__file__).resolve().parent.parent
    / "experiments"
    / "threshold_tuning"
    / "thresholds.json"
)


def load_thresholds(path=THRESHOLD_PATH):
    """Load and validate frozen class-specific thresholds."""

    with open(path, "r") as f:
        config = json.load(f)

    aliases = {
        "pleural": "pleural_thickening"
    }

    config_names = [
        aliases.get(name, name)
        for name in config["class_names"]
    ]

    if config_names != CLASS_NAMES:
        raise ValueError("Threshold class order mismatch.")

    if config["comparison_operator"] != ">=":
        raise ValueError("Unexpected comparison operator.")

    thresholds = {
        aliases.get(name, name): float(value)
        for name, value in config["class_thresholds"].items()
    }

    if set(thresholds) != set(CLASS_NAMES):
        raise ValueError("Threshold labels mismatch.")

    if not all(
        math.isfinite(value) and 0 <= value <= 1
        for value in thresholds.values()
    ):
        raise ValueError("Invalid threshold value.")

    return {
        name: thresholds[name]
        for name in CLASS_NAMES
    }


def predict_image(model, image: Image.Image):
    """Return uncalibrated sigmoid scores."""

    tensor = preprocess_image(image)
    device = next(model.parameters()).device

    tensor = tensor.to(device)

    with torch.inference_mode():
        logits = model(tensor)
        scores = torch.sigmoid(logits)
        scores = scores.squeeze(0).tolist()

    return {
        name: float(score)
        for name, score in zip(CLASS_NAMES, scores)
    }


def classify_scores(scores, thresholds):
    """Convert sigmoid scores into binary predictions."""

    if set(scores) != set(CLASS_NAMES):
        raise ValueError("Prediction labels mismatch.")

    if set(thresholds) != set(CLASS_NAMES):
        raise ValueError("Threshold labels mismatch.")

    return {
        name: int(scores[name] >= thresholds[name])
        for name in CLASS_NAMES
    }
