
import numpy as np
import pytest
from PIL import Image

from app.model import load_model
from app.inference import predict_image
from app.labels import CLASS_NAMES


@pytest.fixture(scope="module")
def model():
    return load_model(
        "checkpoints/baseline_128_epoch2.pth"
    )


def test_prediction_format(model):
    image = Image.fromarray(
        np.random.default_rng(42).integers(
            0, 256, (128, 128), dtype=np.uint8
        )
    )

    scores = predict_image(model, image)

    assert len(scores) == 14
    assert list(scores.keys()) == CLASS_NAMES

    for score in scores.values():
        assert 0.0 <= score <= 1.0


def test_prediction_reproducibility(model):
    image = Image.new("L", (128, 128), color=128)

    first = predict_image(model, image)
    second = predict_image(model, image)

    assert first.keys() == second.keys()

    for class_name in CLASS_NAMES:
        assert first[class_name] == pytest.approx(
            second[class_name],
            abs=1e-6
        )
