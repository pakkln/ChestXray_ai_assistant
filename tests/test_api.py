
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from app.labels import CLASS_NAMES


def make_png():
    image = Image.new("L", (128, 128), color=128)
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_health():
    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_valid_prediction():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={
                "file": (
                    "test.png",
                    make_png(),
                    "image/png",
                )
            },
        )

    assert response.status_code == 200

    
    data = response.json()

    assert data["model"] == "baseline_128_epoch2"

    scores = data["scores"]

    assert len(scores) == 14
    assert list(scores.keys()) == CLASS_NAMES

    for score in scores.values():
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0

    assert "disclaimer" in data



def test_invalid_prediction():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={
                "file": (
                    "invalid.png",
                    b"not an image",
                    "image/png",
                )
            },
        )

    assert response.status_code == 422
