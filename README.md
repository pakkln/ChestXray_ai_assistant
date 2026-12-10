# Chest X-ray AI Assistant

An end-to-end medical imaging AI application for multi-label chest X-ray classification using PyTorch, ResNet-18, Grad-CAM, FastAPI, Gradio, and Docker.

**Research and education only. Not intended for clinical diagnosis.**

**0.8065 test macro AUROC · 4.55× baseline macro recall · 2.37× baseline macro F1 · 27 passing automated tests**

The class-specific decision policy improved test macro recall from 7.67% to 34.92% and macro F1 from 0.1108 to 0.2623, without retraining. Macro precision decreased from 0.3091 to 0.2175.

## Overview

This project demonstrates the complete machine learning engineering workflow, from dataset exploration and model training to evaluation, explainability, automated testing, and containerized deployment.

The model produces scores for 14 chest X-ray findings using the ChestMNIST dataset.

## Application Demo
### Video Demonstration

<!-- Replace this comment with the updated demo video link after publication. -->

### Multi-label Prediction and Grad-CAM

![Prediction and Grad-CAM](assets/prediction.png)

The interactive application displays 14 finding scores, frozen thresholds and binary decisions alongside a class-specific Grad-CAM visualization. Positive decisions do not confirm disease, and negative decisions do not rule it out.

<details>
<summary>View additional application screenshots</summary>

### Gradio Interface

![Gradio Interface](assets/interface.png)

### FastAPI Inference

![FastAPI Response](assets/api.png)

</details>

## Features

- Transfer learning with pretrained ResNet-18.
- Multi-label classification of 14 findings.
- Baseline and weighted BCE experiments.
- Held-out test set evaluation.
- Validation-based global and class-specific threshold optimization without retraining.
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
| Loss function | Unweighted BCEWithLogitsLoss |
| Selected epoch | 2 |

### Original Baseline Results (Threshold = 0.5)

| Metric | Value |
|---|---:|
| Validation Macro AUROC | 0.807825 |
| Test Macro AUROC | 0.8065 |
| Test Loss | 0.1560 |
| Macro Precision | 0.3091 |
| Macro Recall | 0.0767 |
| Macro F1-score | 0.1108 |

Macro AUROC measures the model's ability to rank positive samples above negative samples across all 14 findings.

The low baseline recall motivated a subsequent threshold-tuning experiment. The original checkpoint and baseline results were preserved.

### Post-Training Threshold Optimization

The same epoch-2 checkpoint was restored and its validation and test baseline metrics were reproduced. Using the 11,219 validation images, thresholds from 0.01 to 0.99 (step 0.01) were evaluated to maximize macro F1 for a shared global threshold and individual F1 for each of the 14 findings. The first maximum was selected in case of a tie. Thresholds were frozen before the subsequent evaluation on 22,433 official test images. All configurations used identical sigmoid scores, with a positive prediction when the score was greater than or equal to its threshold. No retraining was performed.

| Test metric | Baseline (0.50) | Global (0.16) | Class-specific |
|---|---:|---:|---:|
| Macro AUROC | 0.8065 | 0.8065 | 0.8065 |
| Macro Precision | **0.3091** | 0.2096 | 0.2175 |
| Macro Recall | 0.0767 | 0.3428 | **0.3492** |
| Macro F1-score | 0.1108 | 0.2385 | **0.2623** |

Class-specific tuning increased test macro recall by **27.25 percentage points (4.55×)** and macro F1 by **15.15 percentage points (2.37×)**, while precision decreased by 9.17 percentage points. AUROC remained unchanged because the underlying scores and model weights were unchanged.

![Test threshold comparison](experiments/threshold_tuning/test_threshold_comparison.png)

| Validation metric | Baseline | Global | Class-specific |
|---|---:|---:|---:|
| Macro AUROC | 0.8078 | 0.8078 | 0.8078 |
| Macro Precision | 0.2975 | 0.1981 | 0.2203 |
| Macro Recall | 0.0652 | 0.3454 | 0.3576 |
| Macro F1-score | 0.0948 | 0.2355 | 0.2682 |

### Per-Class Analysis

![Per-class F1 comparison](experiments/threshold_tuning/per_class_f1_comparison.png)

Effusion had the highest class-specific test F1 in the comparison. Pneumonia and hernia remained challenging despite threshold tuning. Some findings, including cardiomegaly, performed slightly better with the global threshold than with class-specific thresholds on test data. The hernia threshold reached the lower search boundary (0.01), and only 41 positive validation examples were available for that finding.

### Reproducibility and Deployment Status

The [threshold-tuning experiment](experiments/threshold_tuning/) contains the notebook, frozen threshold configuration, validation search results, baseline verification, test metrics and visualizations. See [thresholds.json](experiments/threshold_tuning/thresholds.json) for the exact class order and thresholds.

These are offline benchmark results on the previously evaluated official test split, not a new independent test cohort. Test labels were not used for threshold selection. The frozen class-specific decision policy is integrated into the shared inference pipeline used by FastAPI and Gradio. Local automated tests passed, and Docker startup, API health, and threshold loading in the API container were verified. The improved metrics do not establish clinical reliability.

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
    I --> N[Class-specific Decision Logic]
    T[Frozen thresholds.json] --> N
    I --> J[JSON Response]
    I --> K[Gradio Results]
    N --> J
    N --> K
    F --> L[Class-specific Grad-CAM]
    C --> L
    L --> M[Heatmap Overlay]
```

Both application interfaces reuse the same image decoding, preprocessing, model loading, prediction functions, and threshold-based decision logic to reduce duplication and maintain consistent inference behavior.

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
├── experiments/
│   └── threshold_tuning/
│       ├── thresholds.json
│       ├── experiment_summary.json
│       ├── test_comparison.csv
│       └── ...
├── tests/
├── Dockerfile
├── compose.yml
├── requirements.txt
├── MODEL_CARD.md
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

Download `baseline_128_epoch2.pth` from [GitHub Releases](https://github.com/pakkln/ChestXray_ai_assistant/releases) and place it at:

```text
checkpoints/baseline_128_epoch2.pth
```

The checkpoint contains the trained model weights and configuration.

The checkpoint is required before starting either application interface. No retraining is required.

Verify its SHA-256 checksum from the repository root:

```bash
shasum -a 256 -c checkpoints/SHA256SUMS.txt
```

## Running Locally

### Gradio Demo

```bash
python -m app.demo
```

Open http://127.0.0.1:7860.

The interface supports image upload, a table of 14 finding scores, class-specific thresholds and binary decisions, and class-specific Grad-CAM visualization.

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

The response contains the model identifier (`model`), uncalibrated finding `scores`, `threshold_strategy`, `thresholds`, binary `predictions` (0 or 1), and a research-use `disclaimer`.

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

The automated test suite contains **27 passing tests** covering image decoding, input validation, preprocessing, model inference, API endpoints, Gradio input handling, and threshold loading and classification logic. All 27 tests passed in a Python 3.12.6 virtual environment (5.14 seconds, one dependency deprecation warning).
Earlier smoke tests checked PNG prediction consistency between FastAPI and Gradio and limited DICOM decoding using a synthetic DICOM image. After threshold integration, both Docker services started successfully, the API health endpoint returned `{"status":"ok"}`, and all 14 thresholds loaded correctly inside the API container. These software checks do not establish clinical validity.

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
- Limited macro recall (0.3492) and precision (0.2175) even after threshold tuning.
- Thresholds optimized for F1, not clinical costs; rare-class thresholds may be unstable.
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
