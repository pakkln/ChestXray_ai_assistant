from contextlib import asynccontextmanager
import os

from fastapi import FastAPI, File, HTTPException, UploadFile

from app.model import load_model
from app.inference import (
    predict_image,
    load_thresholds,
    classify_scores,
)

from app.image_io import (
    decode_image,
    InvalidImageError,
    MAX_FILE_SIZE,
)

MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "checkpoints/baseline_128_epoch2.pth"
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = load_model(MODEL_PATH)

    app.state.thresholds = load_thresholds()

    yield

    app.state.model = None
    app.state.thresholds = None


app = FastAPI(
    title="Chest X-ray AI Assistant",
    description="Research and education only. Not for clinical diagnosis.",
    lifespan=lifespan,
)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    content = await file.read(MAX_FILE_SIZE + 1)

    if len(content) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail="File exceeds 10 MB",
        )

    try:
        image = decode_image(content)

    except InvalidImageError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    scores = predict_image(app.state.model, image)

    predictions = classify_scores(
        scores,
        app.state.thresholds
    )

    return {
        "model": "baseline_128_epoch2",
        "scores": scores,
        "threshold_strategy": "class_specific",
        "thresholds": app.state.thresholds,
        "predictions": predictions,
        "disclaimer": (
            "Research and education only. "
            "Not for clinical diagnosis."
        ),
    }
