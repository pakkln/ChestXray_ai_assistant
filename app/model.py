from pathlib import Path

import torch
import torch.nn as nn
from torchvision.models import resnet18


NUM_CLASSES = 14
IMAGE_SIZE = 128


def create_model():
    """Create ResNet-18 for multi-label classification."""

    model = resnet18(weights=None)
    model.fc = nn.Linear(
        model.fc.in_features,
        NUM_CLASSES,
    )

    return model


def load_model(checkpoint_path, device="cpu"):
    """Restore trained weights for inference."""

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}"
        )

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    config = checkpoint["config"]

    if config["num_classes"] != NUM_CLASSES:
        raise ValueError("Unexpected number of classes")

    if config["image_size"] != IMAGE_SIZE:
        raise ValueError("Unexpected image size")

    model = create_model()

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model = model.to(device)
    model.eval()

    return model