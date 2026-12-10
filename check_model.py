
import torch

from app.model import load_model

CHECKPOINT_PATH = "checkpoints/baseline_128_epoch2.pth"

model = load_model(CHECKPOINT_PATH, device="cpu")

print("Model in training mode:", model.training)
print("Classifier:", model.fc)
dummy_input = torch.randn(1, 3, 128, 128)

with torch.inference_mode():
    logits = model(dummy_input)

print("Output shape:", logits.shape)

assert logits.shape == (1, 14)
assert model.training is False

print("Model-loading smoke test passed")
