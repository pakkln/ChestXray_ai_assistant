
import numpy as np
from PIL import Image

from app.model import load_model
from app.inference import predict_image


model = load_model(
    "checkpoints/baseline_128_epoch2.pth"
)

rng = np.random.default_rng(42)
image = Image.fromarray(
    rng.integers(
        0, 256, size=(128, 128), dtype=np.uint8
    )
)

predictions = predict_image(model, image)

assert len(predictions) == 14
assert all(0 <= score <= 1 for score in predictions.values())

for name, score in predictions.items():
    print(f"{name:20s}: {score:.4f}")

print("Inference smoke test passed")
