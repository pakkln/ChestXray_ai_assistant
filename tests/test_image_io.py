
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from app.image_io import (
    decode_image,
    InvalidImageError,
    MAX_FILE_SIZE,
)


def make_png():
    image = Image.fromarray(
        np.zeros((128, 128), dtype=np.uint8)
    )
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_valid_png():
    image = decode_image(make_png())

    assert image.size == (128, 128)
    assert image.mode == "RGB"


@pytest.mark.parametrize("data", [
    b"",
    b"not an image",
    b"\x89PNG\r\n\x1a\ncorrupted",
])
def test_invalid_file(data):
    with pytest.raises(InvalidImageError):
        decode_image(data)


def test_oversized_file():
    data = b"x" * (MAX_FILE_SIZE + 1)

    with pytest.raises(InvalidImageError):
        decode_image(data)


def test_reject_jpeg():
    image = Image.new("RGB", (128, 128))
    buffer = BytesIO()
    image.save(buffer, format="JPEG")

    with pytest.raises(InvalidImageError):
        decode_image(buffer.getvalue())

def test_reject_large_dimensions(monkeypatch):
    monkeypatch.setattr("app.image_io.MAX_PIXELS", 100)

    with pytest.raises(
        InvalidImageError,
        match="dimensions"
    ):
        decode_image(make_png())


def test_reject_animated_png():
    first = Image.new("RGB", (16, 16), "black")
    second = Image.new("RGB", (16, 16), "white")

    buffer = BytesIO()

    first.save(
        buffer,
        format="PNG",
        save_all=True,
        append_images=[second],
        duration=100,
        loop=0,
    )

    with pytest.raises(
        InvalidImageError,
        match="Animated"
    ):
        decode_image(buffer.getvalue())


def test_reject_corrupted_dicom():
    data = b"\0" * 128 + b"DICM"

    with pytest.raises(InvalidImageError):
        decode_image(data)