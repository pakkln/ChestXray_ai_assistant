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
| Loss function | BCEWithLogitsLoss |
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

The held-out test set was reserved for final evaluation.

## 5. Evaluation Results

### Validation Performance

| Metric | Value |
|---|---:|
| Macro AUROC | 0.807825 |

### Held-Out Test Performance

| Metric | Value |
|---|---:|
| Macro AUROC | 0.8065 |
| Test Loss | 0.1560 |
| Macro Precision | 0.3091 |
| Macro Recall | 0.0767 |
| Macro F1-score | 0.1108 |

Macro metrics assign equal importance to each finding when calculating the average.

Although the model demonstrates ranking capability, its low macro recall and F1-score indicate substantial limitations in threshold-based classification.

The reported AUROC should not be interpreted as classification accuracy or clinical effectiveness.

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

### Low Threshold-Based Recall

The measured macro recall of 0.0767 indicates that many positive findings are missed under the evaluated classification setup.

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

## 9. Future Improvements

- Validation-based class-specific threshold selection.
- Further investigation of class imbalance.
- Probability calibration.
- Higher-resolution image experiments.
- Detailed per-class error analysis.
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