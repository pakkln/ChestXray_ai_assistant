
import numpy as np
from PIL import Image

from app.preprocessing import preprocess_image


array = np.random.default_rng(42).integers(
    0, 256, size=(256, 256), dtype=np.uint8
)

image = Image.fromarray(array, mode="L")

tensor = preprocess_image(image)

print("Tensor shape:", tensor.shape)
print("Tensor dtype:", tensor.dtype)
print("Contains NaN:", tensor.isnan().any().item())

assert tensor.shape == (1, 3, 128, 128)
assert not tensor.isnan().any()

print("Preprocessing smoke test passed")
