
from io import BytesIO

import numpy as np
from PIL import Image

from app.image_io import decode_png, InvalidImageError


# Create a valid test PNG
array = np.zeros((128, 128), dtype=np.uint8)
image = Image.fromarray(array)

buffer = BytesIO()
image.save(buffer, format="PNG")
valid_png = buffer.getvalue()

# Test 1: Valid PNG
result = decode_png(valid_png)
assert result.size == (128, 128)
assert result.mode == "RGB"
print("Valid PNG: PASS")


# Test 2: Invalid data
try:
    decode_png(b"not an image")
    print("Invalid data: FAIL")
except InvalidImageError:
    print("Invalid data: PASS")


# Test 3: JPEG disguised as PNG
buffer = BytesIO()
image.save(buffer, format="JPEG")

try:
    decode_png(buffer.getvalue())
    print("Fake PNG: FAIL")
except InvalidImageError:
    print("Fake PNG: PASS")
