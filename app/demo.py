import os
import gradio as gr

from app.model import load_model
from app.inference import (
    predict_image,
    load_thresholds,
    classify_scores,
)
from pathlib import Path

from app.image_io import (
    decode_image,
    InvalidImageError,
    MAX_FILE_SIZE,
)
from app.labels import CLASS_NAMES
from app.preprocessing import preprocess_image
from app.gradcam import generate_gradcam, create_overlay


MODEL_PATH = os.getenv(
    "MODEL_PATH",
    "checkpoints/baseline_128_epoch2.pth",
)
model = load_model(MODEL_PATH)
thresholds = load_thresholds()

CUSTOM_CSS = """
.gradio-container {
    max-width: 1600px !important;
    margin: auto !important;
}

#image-panel img, #cam-panel img {
    object-fit: contain !important;
}
"""



def run_prediction(file_path, selected_class):
    if file_path is None:
        raise gr.Error("Please upload an image.")

    if selected_class not in CLASS_NAMES:
        raise gr.Error("Invalid finding selected.")

    try:
        with Path(file_path).open("rb") as f:
            content = f.read(MAX_FILE_SIZE + 1)

        if len(content) > MAX_FILE_SIZE:
            raise InvalidImageError(
                "File size exceeded maximum."
            )

        image = decode_image(content)

    except InvalidImageError as exc:
        raise gr.Error(str(exc)) from exc

    except OSError as exc:
        raise gr.Error(
            "Unable to read uploaded file"
        ) from exc

    scores = predict_image(model, image)
    predictions = classify_scores(scores, thresholds)

    results = [
        [
            name.replace("_", " ").title(),
            round(scores[name], 4),
            thresholds[name],
            "Positive" if predictions[name] == 1 else "Negative"
        ]
        for name in sorted(
            CLASS_NAMES,
            key=lambda name: scores[name],
            reverse=True
        )
    ]

    results.sort(key=lambda row: row[1], reverse=True)

    class_idx = CLASS_NAMES.index(selected_class)

    device = next(model.parameters()).device
    tensor = preprocess_image(image).to(device)

    _, cam = generate_gradcam(
        model,
        tensor,
        class_idx,
    )

    overlay = create_overlay(image, cam)

    return results, image, overlay





with gr.Blocks(
    title="Chest X-ray AI Assistant"
) as demo:

    gr.Markdown("""
        # Chest X-ray AI Assistant

        ResNet-18 · ChestMNIST · 14 Findings

        **Test AUROC: 0.8065 · Recall: 0.3492 · F1: 0.2623**

        Validation-optimized class-specific thresholds.

        *Research and education only. Scores are uncalibrated.*
        """)

    with gr.Row(equal_height=False):

        # LEFT: Upload and original image
        with gr.Column(scale=3, min_width=260):
            image_input = gr.File(
                label="Upload PNG or DICOM",
                file_types=[".png", ".dcm"],
                type="filepath",
            )

            predict_button = gr.Button(
                "Analyze Image",
                variant="primary",
            )

            original_output = gr.Image(
                label="Original X-ray",
                height=360,
                interactive=False,
                elem_id="image-panel",
            )

        # MIDDLE: Model scores
        with gr.Column(scale=5, min_width=440):
            scores_output = gr.Dataframe(
                headers=[
                    "Finding",
                    "Score",
                    "Cutoff",
                    "Prediction",
                ],
                datatype=["str", "number", "number", "str"],
                label="Classification Results",
                interactive=False,
                wrap=False,
                max_height=650,
            )

        # RIGHT: Grad-CAM
        with gr.Column(scale=3, min_width=260):
            class_selector = gr.Dropdown(
                choices=CLASS_NAMES,
                value="effusion",
                label="Grad-CAM Finding",
            )

            heatmap_output = gr.Image(
                label="Grad-CAM Overlay",
                height=360,
                interactive=False,
                elem_id="cam-panel",
            )

            gr.Markdown(
                "Heatmaps show model sensitivity, "
                "not confirmed disease location."
            )

    predict_button.click(
        fn=run_prediction,
        inputs=[image_input, class_selector],
        outputs=[
            scores_output,
            original_output,
            heatmap_output,
        ],
    )



if __name__ == "__main__":
    demo.launch(css=CUSTOM_CSS)
