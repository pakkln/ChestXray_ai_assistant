import pytest
import gradio as gr

from app.demo import run_prediction
from app.labels import CLASS_NAMES
from app.image_io import MAX_FILE_SIZE


def test_missing_image():
    with pytest.raises(gr.Error, match="upload"):
        run_prediction(None, CLASS_NAMES[0])


def test_invalid_class():
    with pytest.raises(gr.Error, match="Invalid finding"):
        run_prediction("example.png", "unknown")


def test_oversized_upload(tmp_path):
    path = tmp_path / "large.png"
    path.write_bytes(b"x" * (MAX_FILE_SIZE + 1))

    with pytest.raises(gr.Error, match="File size"):
        run_prediction(str(path), CLASS_NAMES[0])


def test_corrupted_upload(tmp_path):
    path = tmp_path / "corrupted.png"
    path.write_bytes(b"not an image")

    with pytest.raises(gr.Error, match="Unsupported format"):
        run_prediction(str(path), CLASS_NAMES[0])
        