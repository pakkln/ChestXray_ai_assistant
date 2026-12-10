# Chest X-ray AI Assistant

An end-to-end medical imaging AI application for multi-label chest X-ray classification using PyTorch, ResNet-18, Grad-CAM, FastAPI, Gradio, and Docker.

**Research and education only. Not intended for clinical diagnosis.**

## Overview

This project demonstrates the complete machine learning engineering workflow, from dataset exploration and model training to evaluation, explainability, automated testing, and containerized deployment.

The model produces scores for 14 chest X-ray findings using the ChestMNIST dataset.

## Features

- Transfer learning with pretrained ResNet-18.
- Multi-label classification of 14 findings.
- Baseline and weighted BCE experiments.
- Held-out test set evaluation.
- Class-specific Grad-CAM visualization.
- Interactive Gradio interface.
- FastAPI inference endpoints.
- Shared preprocessing and inference pipeline.
- PNG and limited DICOM input support.
- Input validation and error handling.
- Automated testing with pytest.
- Containerized deployment using Docker Compose.

## Model Performance

The final model was selected using validation performance and evaluated on the held-out test set.

| Configuration | Value |
|---|---|
| Dataset | ChestMNIST |
| Architecture | ResNet-18 |
| Input resolution | 128 × 128 |
| Output classes | 14 |
| Loss function | BCEWithLogitsLoss |
| Selected epoch | 2 |

### Evaluation Results

| Metric | Value |
|---|---:|
| Validation Macro AUROC | 0.807825 |
| Test Macro AUROC | 0.8065 |
| Test Loss | 0.1560 |
| Macro Precision | 0.3091 |
| Macro Recall | 0.0767 |
| Macro F1-score | 0.1108 |

Macro AUROC measures the model's ability to rank positive samples above negative samples across all 14 findings.

Despite the relatively stronger AUROC, the low recall and F1-score indicate substantial limitations in threshold-based classification. The model is not suitable for clinical decision-making.

## System Architecture

```mermaid
flowchart TD
    A[PNG or supported DICOM] --> B[FastAPI]
    A --> C[Gradio]
    B --> D[Shared Image Decoder]
    C --> D
    D --> E[Shared Preprocessing]
    E --> F[ResNet-18]
    G[Trained Checkpoint] --> F
    F --> H[14 Logits]
    H --> I[Sigmoid Scores]
    I --> J[JSON Response]
    I --> K[Gradio Results]
    F --> L[Class-specific Grad-CAM]
    C --> L
    L --> M[Heatmap Overlay]
```

Both application interfaces reuse the same image decoding, preprocessing, model loading, and prediction functions to reduce duplication and maintain consistent inference behavior.

## Repository Structure

```text
chest-xray-ai-assistant/
├── app/
│   ├── model.py
│   ├── preprocessing.py
│   ├── inference.py
│   ├── image_io.py
│   ├── labels.py
│   ├── gradcam.py
│   ├── main.py
│   └── demo.py
├── checkpoints/
├── notebooks/
├── tests/
├── Dockerfile
├── compose.yml
├── requirements.txt
└── README.md
```

## Installation

Python 3.12 is recommended.

Create a virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### Model Checkpoint

Place the trained checkpoint at:

```text
checkpoints/baseline_128_epoch2.pth
```

The checkpoint contains the trained model weights and configuration.

The checkpoint is required before starting either application interface.

## Running Locally

### Gradio Demo

```bash
python -m app.demo
```

Open http://127.0.0.1:7860.

The interface supports image upload, 14 finding scores, and class-specific Grad-CAM visualization.

### FastAPI

```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Interactive API documentation:

http://127.0.0.1:8000/docs

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Service health check |
| POST | /predict | Image classification |

Example prediction request:

```bash
curl -X POST \
  -F "file=@example.png" \
  http://127.0.0.1:8000/predict
```

The response contains the model identifier, 14 finding scores, and a research-use disclaimer.

## Docker Deployment

With the checkpoint placed in the checkpoints directory:

```bash
docker compose up --build -d
```

Access the services:

- Gradio: http://127.0.0.1:7860
- FastAPI: http://127.0.0.1:8000/docs

Stop the services:

```bash
docker compose down
```

## Testing

Install development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

Run automated tests:

```bash
python -m pytest -q
```

The automated test suite contains 22 passing tests covering image decoding, input validation, preprocessing, model inference, API endpoints, and Gradio input handling. All 22 tests passed in an isolated Python 3.12.6 virtual environment.
PNG predictions were also checked for consistency between FastAPI and Gradio. Limited DICOM decoding was evaluated using a synthetic DICOM smoke test.

## Image Input Support

The application accepts PNG and a restricted subset of DICOM images.

DICOM support is limited to:

- CR and DX modalities.
- Single-frame grayscale images.
- MONOCHROME2 photometric interpretation.
- Supported uncompressed little-endian transfer syntaxes.
- 8-bit or 16-bit pixel storage.

DICOM decoding support does not establish clinical performance on real-world DICOM images.

## Explainability

Grad-CAM generates a class-specific heatmap showing image regions that influence the selected model output.

The heatmap represents model sensitivity rather than confirmed disease location or medical segmentation.

## Limitations

- Class imbalance and potential label noise in ChestMNIST.
- Reduced spatial information from 128 × 128 images.
- Low macro recall and F1-score under the evaluated classification setup.
- Uncalibrated sigmoid scores.
- Limited DICOM compatibility.
- No external clinical validation.
- Potential distribution shift when processing images from other institutions or imaging devices.

## Technology Stack

PyTorch · torchvision · MedMNIST · NumPy · scikit-learn · Pillow · pydicom · FastAPI · Gradio · Docker · pytest

## Medical Disclaimer

This project is intended exclusively for research, education, and demonstration of machine learning engineering techniques.

It is not a medical device and must not be used for diagnosis, screening, treatment decisions, or replacement of qualified healthcare professionals.

## Model Card

See [MODEL_CARD.md](MODEL_CARD.md) for detailed
model specifications, evaluation results, dataset
limitations, intended use, and medical safety
considerations.

## Application Demo

### Video Demonstration

<!-- Insert GitHub video URL after publication -->

### Multi-label Prediction and Grad-CAM

![Prediction and Grad-CAM](assets/prediction.png)

The interactive application displays 14 finding scores alongside a class-specific Grad-CAM visualization.

<details>
<summary>View additional application screenshots</summary>

### Gradio Interface

![Gradio Interface](assets/interface.png)

### FastAPI Inference

![FastAPI Response](assets/api.png)

</details>