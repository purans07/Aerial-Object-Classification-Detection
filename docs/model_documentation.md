# Model Documentation and Evaluation

All figures below are recorded in the project's saved histories and evaluation reports. Training and inference were CPU-based. Model tasks and metrics are different; classification accuracy is not comparable to object-detection mAP.

## Custom CNN

**Purpose:** assign Bird or Drone to one complete image.

- Four convolution blocks, each Conv/BatchNorm/ReLU/MaxPool/Dropout, with channels 32, 64, 128, and 256.
- Adaptive average pooling and a two-class linear head.
- Input: RGB image transformed to 224 × 224; label indices Bird = 0 and Drone = 1.
- Training: 30 completed epochs; CPU; batch 16; Adam; CrossEntropyLoss; seed 42; learning-rate scheduler and early stopping enabled.
- Trainable parameters: 389,410.
- Test split: 215 original test images.

| Metric | Result |
|---|---:|
| Accuracy | 85.58% |
| Macro precision | 85.33% |
| Macro recall | 85.41% |
| Macro F1 | 85.37% |

Saved results: `reports/custom_cnn_evaluation.json`, `reports/custom_cnn_classification_report.txt`, and `reports/figures/custom_cnn_*`.

## MobileNetV2

**Purpose:** transfer-learning Bird/Drone classifier used by the application.

- TorchVision MobileNetV2 initialized with ImageNet `IMAGENET1K_V2` weights.
- The ImageNet feature extractor was frozen during the recorded run; the new two-class classifier head was trainable.
- Input: RGB; the weight metadata defines resize, center crop, tensor conversion, and ImageNet mean/std normalization.
- Training: batch 8, Adam, CrossEntropyLoss, ReduceLROnPlateau, seed 42, and training-only augmentation. The run was resumed after five completed epochs and finished at epoch 15. The best validation-loss checkpoint is epoch 14.
- Total parameters: 2,226,434; trainable parameters: 2,562.
- Test split: 215 original test images, evaluated after checkpoint selection.

| Metric | Result |
|---|---:|
| Accuracy | 97.21% |
| Macro precision | 97.16% |
| Macro recall | 97.16% |
| Macro F1 | 97.16% |

Per-class test results: Bird precision/recall/F1 97.52%/97.52%/97.52%; Drone 96.81%/96.81%/96.81%. The saved confusion matrix is `[[118, 3], [3, 91]]` in Bird, Drone order, with true classes on rows.

Saved results: `models/mobilenet_v2/{best_model.pth,final_model.pth,training_history.json,model_config.json}`, `reports/mobilenet_evaluation.json`, `reports/mobilenet_classification_report.txt`, and `reports/figures/mobilenet_*`.

Recorded elapsed time was 3,058.7 seconds across two CPU process sessions through plots and test evaluation. The first session stopped after five completed epochs; the run resumed from its recovery checkpoint. MobileNetV2 training and evaluation are complete in the current artifacts.

## YOLO26n

**Purpose:** local object detection with per-object class and bounding box.

- Ultralytics YOLO26n initialized from pretrained weights.
- Input image size during training/evaluation: 320 pixels; batch 8; CPU; seed 42; six completed epochs.
- Dataset classes: ID 0 `Bird`, ID 1 `drone`.
- The application loads `models/yolo/phase5_yolo26n_cpu/weights/best.pt` and uses Ultralytics prediction and rendering.
- Test split: 224 images; held-out test data was not used for training or model selection.

| Metric | Result |
|---|---:|
| Precision | 87.11% |
| Recall | 75.30% |
| mAP@50 | 82.16% |
| mAP@50–95 | 52.55% |
| Recorded CPU inference | 33.22 ms/image |
| Best checkpoint size | 5.17 MiB |

Per-class results:

| Class | Precision | Recall | mAP@50 | mAP@50–95 |
|---|---:|---:|---:|---:|
| Bird | 85.87% | 61.02% | 73.32% | 45.40% |
| drone | 88.36% | 89.58% | 91.00% | 59.71% |

**Quality limitation:** 81 labels are empty and all remain pending human review; nine are in the test split. These empty labels may be true negatives or missing boxes. The results are therefore provisional and must not be treated as final ground truth quality. Do not auto-correct them or tune against the test metrics.

Saved results: `reports/yolo/evaluation.json`, `reports/yolo/evaluation_report.md`, `reports/yolo/detection_report.txt`, and `reports/figures/yolo/`.

## Checkpoints and reproducibility

The app uses saved best checkpoints and does not train at inference time. Configuration, training histories, seeds, optimizer settings, and evaluation summaries are stored with the project. To reproduce training, use the scripts in `src/`, the matching local datasets, and the YAML configuration; review the checkpoint/resume behavior and data caveats before running a full job.
