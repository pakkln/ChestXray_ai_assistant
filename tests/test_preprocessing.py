import pytest
import torch

from PIL import Image
from app.preprocessing import preprocess_image


def test_preprocessing_shape():
    image = Image.new("L", (64, 64), color=128)

    tensor = preprocess_image(image)

    assert tensor.shape == (1, 3, 128, 128)
    assert tensor.dtype == torch.float32
    assert torch.isfinite(tensor).all()


def test_preprocessing_consistency():
    image = Image.new("L", (128, 128), color=128)

    grayscale = preprocess_image(image)
    rgb = preprocess_image(image.convert("RGB"))

    torch.testing.assert_close(grayscale, rgb)


def test_preprocessing_normalization():
    image = Image.new("L", (128, 128), color=128)

    tensor = preprocess_image(image)

    mean = torch.tensor([0.485, 0.456, 0.406])
    std = torch.tensor([0.229, 0.224, 0.225])

    expected = (128 / 255.0 - mean) / std

    torch.testing.assert_close(
        tensor[0, :, 0, 0],
        expected
    )


def test_invalid_preprocessing_input():
    with pytest.raises(TypeError):
        preprocess_image("not an image")