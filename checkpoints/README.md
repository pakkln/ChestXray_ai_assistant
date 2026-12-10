# Model Checkpoint

This directory stores the trained ResNet-18 checkpoint required for inference.

## Checkpoint Details

| Property | Value |
|---|---|
| Filename | `baseline_128_epoch2.pth` |
| Architecture | ResNet-18 |
| Dataset | ChestMNIST |
| Image resolution | 128 × 128 |
| Output classes | 14 |
| Training loss | BCEWithLogitsLoss |
| Selected epoch | 2 |
| Validation macro AUROC | 0.807825 |
| Test macro AUROC | 0.8065 |

## Download

The trained checkpoint is distributed through [GitHub Releases](https://github.com/pakkln/ChestXray_ai_assistant/releases).

Download `baseline_128_epoch2.pth` and place it inside this directory.

Expected location:

`checkpoints/baseline_128_epoch2.pth`

## Checkpoint Verification

Verify the downloaded checkpoint against the checksum recorded in `SHA256SUMS.txt`.

On macOS, run:

`shasum -a 256 checkpoints/baseline_128_epoch2.pth`

Compare the resulting hash with the recorded SHA-256 checksum.

## Threshold Optimization

The same checkpoint was used for both baseline evaluation and post-training threshold optimization.

No model weights were modified during threshold tuning.

The validation-optimized threshold configuration and experimental results are available in [experiments/threshold_tuning](../experiments/threshold_tuning/).

## Medical Disclaimer

This checkpoint is intended exclusively for research and educational purposes. It must not be used for clinical diagnosis or medical decision-making.
