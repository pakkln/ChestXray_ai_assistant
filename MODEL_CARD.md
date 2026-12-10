# Model Card — Chest X-ray AI Assistant

## 1. Model Details

| Property | Description |
|---|---|
| Model name | Chest X-ray AI Assistant |
| Architecture | ResNet-18 |
| Framework | PyTorch |
| Learning approach | Transfer learning |
| Task | Multi-label image classification |
| Input resolution | 128 × 128 |
| Input channels | 3, converted from grayscale |
| Output dimensions | 14 |
| Output activation | Sigmoid |
| Loss function | Unweighted BCEWithLogitsLoss |
| Selected checkpoint | baseline_128_epoch2.pth |
| Selected epoch | 2 |
| Model status | Research prototype |

## 2. Intended Use

The model was developed to demonstrate an end-to-end machine learning engineering workflow for medical image classification.

### Intended Applications

- Educational demonstrations.
- Medical imaging machine learning experiments.
- Research into multi-label classification.
- Demonstration of model explainability.
- Exploration of model deployment and reproducible inference.

### Out-of-Scope Applications

- Clinical diagnosis.
- Patient screening or triage.
- Treatment recommendations.
- Automated medical decision-making.
- Replacement of radiologists or healthcare professionals.

## 3. Dataset

The model was developed using ChestMNIST, a standardized medical image classification dataset derived from NIH ChestXray14.

| Property | Value |
|---|---:|
| Total images | 112,120 |
| Unique patients | 30,805 |
| Training images | 78,468 |
| Validation images | 11,219 |
| Test images | 22,433 |
| Finding labels | 14 |

The official dataset split was used to separate training, validation, and test data.

The model treats each finding as an independent binary classification target, allowing multiple findings to be associated with the same image.

### Target Labels

- Atelectasis
- Cardiomegaly
- Effusion
- Infiltration
- Mass
- Nodule
- Pneumonia
- Pneumothorax
- Consolidation
- Edema
- Emphysema
- Fibrosis
- Pleural Thickening
- Hernia

An all-zero target vector represents the absence of annotated findings. It does not necessarily establish that a patient is healthy.

## 4. Training Methodology

A pretrained ResNet-18 architecture was adapted for multi-label classification by replacing its final classification layer with a 14-output linear layer.

Grayscale images were converted to three channels and processed at a resolution of 128 × 128 pixels.

Two training approaches were investigated:

- Baseline binary cross-entropy.
- Weighted binary cross-entropy to address class imbalance.

The final model was selected using validation performance. The selected checkpoint was the unweighted BCE model from epoch 2.

The official test set was used for the original evaluation and the subsequent frozen-threshold comparison; its labels were not used to select thresholds.

## 5. Evaluation Results

### Validation Performance

| Metric | Value |
|---|---:|
| Macro AUROC | 0.807825 |

### Original Held-Out Test Performance (Threshold = 0.5)

| Metric | Value |
|---|---:|
| Macro AUROC | 0.8065 |
| Test Loss | 0.1560 |
| Macro Precision | 0.3091 |
| Macro Recall | 0.0767 |
| Macro F1-score | 0.1108 |

Macro metrics assign equal importance to each finding when calculating the average.

The original model demonstrates ranking capability, but its low baseline macro recall and F1 motivated a subsequent post-training threshold experiment.

The reported AUROC should not be interpreted as classification accuracy or clinical effectiveness.

### Post-Training Threshold Optimization

The epoch-2 checkpoint was restored without modifying model weights. The original validation AUROC (0.807825) and original test baseline metrics were reproduced. A shared global threshold was selected by maximizing validation macro F1, and 14 class-specific thresholds were selected by maximizing each finding's validation F1. The search covered 0.01–0.99 in increments of 0.01, selecting the first maximum in the event of a tie. Thresholds were frozen before subsequent test evaluation. A prediction is positive when its sigmoid score is greater than or equal to the corresponding threshold.

All configurations used identical inference scores. The official validation split (11,219 images) was used for threshold selection; the official test split (22,433 images) was used for evaluation only. This is a subsequent evaluation of the same previously evaluated test split, not independent external validation.

| Metric | Baseline validation | Global validation | Class-specific validation |
|---|---:|---:|---:|
| Macro AUROC | 0.8078 | 0.8078 | 0.8078 |
| Macro Precision | 0.2975 | 0.1981 | 0.2203 |
| Macro Recall | 0.0652 | 0.3454 | 0.3576 |
| Macro F1-score | 0.0948 | 0.2355 | 0.2682 |

| Metric | Baseline test | Global test | Class-specific test |
|---|---:|---:|---:|
| Macro AUROC | 0.8065 | 0.8065 | 0.8065 |
| Macro Precision | 0.3091 | 0.2096 | 0.2175 |
| Macro Recall | 0.0767 | 0.3428 | 0.3492 |
| Macro F1-score | 0.1108 | 0.2385 | 0.2623 |

Class-specific tuning increased test macro recall by 27.25 percentage points and macro F1 by 15.15 percentage points, at the cost of a 9.17 percentage-point reduction in macro precision. AUROC was unchanged.

### Frozen Threshold Configuration

The baseline threshold is 0.50 and the optimized global threshold is 0.16.

| Finding (dataset label order) | Class-specific threshold |
|---|---:|
| Atelectasis | 0.18 |
| Cardiomegaly | 0.15 |
| Effusion | 0.33 |
| Infiltration | 0.23 |
| Mass | 0.16 |
| Nodule | 0.16 |
| Pneumonia | 0.04 |
| Pneumothorax | 0.19 |
| Consolidation | 0.16 |
| Edema | 0.26 |
| Emphysema | 0.15 |
| Fibrosis | 0.07 |
| Pleural Thickening (`pleural`) | 0.11 |
| Hernia | 0.01 |

The machine-readable configuration is stored in [thresholds.json](experiments/threshold_tuning/thresholds.json). See [experiment artifacts](experiments/threshold_tuning/) for the search results, per-class test metrics and reproducibility evidence.

## 6. Explainability

Class-specific Gradient-weighted Class Activation Mapping (Grad-CAM) is implemented to visualize image regions that influence the selected model output.

Grad-CAM is intended as an exploratory interpretation tool.

The resulting heatmaps:

- Represent model sensitivity rather than confirmed abnormalities.
- Are not medical segmentation masks.
- Do not establish the correctness of predictions.
- May highlight irrelevant or misleading image regions.

## 7. Dataset and Model Limitations

### Class Imbalance

Some findings occur much less frequently than others. This may affect the model's ability to learn and recognize rare findings.

### Label Noise

ChestMNIST inherits labels automatically extracted from radiology reports. These labels may contain inaccuracies, missing findings, and ambiguities.

### Reduced Image Resolution

Images are processed at 128 × 128 pixels. Downsampling can remove fine anatomical details and subtle abnormalities.

### Limited Threshold-Based Performance

Macro recall increased from 0.0767 to 0.3492 after class-specific tuning, but many annotated positive findings are still missed. Macro precision decreased from 0.3091 to 0.2175. These results do not establish clinical suitability.

### Threshold Selection Limitations

Thresholds were optimized for validation F1, not clinical error costs. Rare findings may have unstable thresholds: hernia had only 41 positive validation samples and its selected threshold was at the lower search boundary. Thresholds may not transfer to other datasets or clinical populations. Threshold tuning does not calibrate scores or improve the underlying ranking ability.

### Lack of Calibration

Sigmoid outputs are uncalibrated model scores. They must not be interpreted as reliable clinical probabilities or diagnostic confidence.

### Distribution Shift

The model may perform differently on images from other hospitals, imaging devices, patient populations, and acquisition protocols.

### Limited DICOM Compatibility

The application supports only a restricted subset of DICOM images. DICOM decoding capability does not establish clinical validity or reliable performance on real-world hospital data.

### External Validation

No external clinical validation or prospective clinical evaluation has been performed.

### Fairness

Performance across demographic and clinical subgroups has not been established. The model should not be assumed to perform equally across populations.

## 8. Deployment

The trained model is integrated into:

- FastAPI for programmatic inference.
- Gradio for interactive visualization.
- Docker for containerized execution.

Both interfaces share image decoding, preprocessing, and inference components.

Automated tests and smoke tests support software reliability but do not establish clinical safety.

The frozen class-specific decision policy is integrated into the shared inference pipeline. FastAPI returns uncalibrated scores, thresholds and binary decisions; Gradio displays the same types of outputs alongside Grad-CAM. The configuration is loaded from `experiments/threshold_tuning/thresholds.json`, with dataset label `pleural` mapped to application label `pleural_thickening`. The Docker image includes the frozen configuration.

All 27 automated tests passed locally under Python 3.12.6, including threshold loading, classification boundaries and API checks. Both Docker services started successfully, the API health endpoint responded successfully, and threshold loading was verified inside the API container. The reported classification metrics remain offline ChestMNIST benchmark results, not clinical or live deployment performance.

## 9. Future Improvements

- Expand end-to-end regression tests for threshold-based decisions across both interfaces and containerized execution.
- Further investigation of class imbalance.
- Probability calibration.
- Higher-resolution image experiments.
- Further per-class error analysis, including false-positive and false-negative review.
- Subgroup and fairness evaluation.
- External dataset validation.
- More comprehensive DICOM compatibility testing.

These items are proposed future work and are not claimed as completed experiments.

## 10. Medical Disclaimer

This model is an experimental research and educational prototype.

It is not a medical device and has not been validated for clinical use. Its outputs must not be used for diagnosis, screening, treatment, or other medical decisions.

## 11. References

- MedMNIST v2: https://medmnist.com/
- MedMNIST v2 paper: https://doi.org/10.1038/s41597-022-01721-8
- ChestXray14 dataset: https://nihcc.app.box.com/v/ChestXray-NIHCC
- ResNet: https://arxiv.org/abs/1512.03385
- Grad-CAM: https://arxiv.org/abs/1610.02391
