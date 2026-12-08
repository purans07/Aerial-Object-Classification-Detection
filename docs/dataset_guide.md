# Dataset Guide

The source images and labels remain local and are not included in Git. This guide records the verified folder expectations, local configuration, and current audit caveats. It does not assert a dataset download source or license.

## Classification dataset

Verified count: **3,319 images**.

| Split | Bird | Drone | Total |
|---|---:|---:|---:|
| Train | 1,414 | 1,248 | 2,662 |
| Validation | 217 | 225 | 442 |
| Test | 121 | 94 | 215 |
| **Total** | **1,752** | **1,567** | **3,319** |

Expected structure:

```text
classification_dataset/
├── train/
│   ├── bird/
│   └── drone/
├── valid/
│   ├── bird/
│   └── drone/
└── test/
    ├── bird/
    └── drone/
```

Labels are inferred from class-directory names and encoded Bird = 0, Drone = 1. Existing split membership is preserved. The standard classifier input is RGB at 224 × 224; training-only augmentation is configured in `config/config.yaml` and the training pipeline.

## Detection dataset

Verified count: **3,400 images**.

| Split | Images |
|---|---:|
| Train | 2,728 |
| Validation (`valid`) | 448 |
| Test | 224 |
| **Total** | **3,400** |

Expected structure:

```text
object_detection_Dataset/
├── train/
│   ├── images/
│   └── labels/
├── valid/
│   ├── images/
│   └── labels/
└── test/
    ├── images/
    └── labels/
```

Every image has a paired same-stem `.txt` annotation file. A non-empty row uses the Ultralytics YOLO detection format:

```text
class_id x_center y_center width height
```

Coordinates and dimensions are normalized to `[0, 1]`; width and height must be positive and the box must remain inside image bounds. The verified class mapping in `config/detection.yaml` is `0: Bird`, `1: drone`.

## Local configuration

- `src/utils.py` defines dataset defaults at `<repository-root>/classification_dataset` and `<repository-root>/object_detection_Dataset`.
- `config/config.yaml` records classification size, split labels, class mapping, and preprocessing/training options. The Custom CNN script reads its classification dataset root from this file relative to the config file.
- `config/detection.yaml` provides corrected train/validation/test image paths and class names for Ultralytics. Its `path` default is `./object_detection_Dataset` relative to the current working directory when project scripts are run from the repository root.
- `config/yolo_training.yaml` records the existing CPU training setup (320-pixel image size, batch 8, six epochs, seed 42).

The app pages and data-exploration defaults use the root paths from `src/utils.py`; MobileNetV2 training also uses the classification folder at that default location. Changing a YAML value alone does not redirect all app pages or scripts. Keep datasets beside `app.py`, or update the relevant path constants and configuration together and test the affected workflow. Run the read-only validators before data work. Do not edit the original dataset YAMLs or annotations.

## Empty-label audit

The structural audit found **81 empty label files**: 66 in train, 6 in validation, and 9 in test. The paired images were readable at inspection time. An empty file can mean a genuine negative or an annotation omission. AI screening suggested likely objects in 79 images and left two uncertain; this is not human approval.

The human review CSV currently reports **0 reviewed and 81 pending**. No corrected label files have been approved or saved. Review outputs are kept in `reports/yolo/annotation_audit/`; contact sheets contain source image copies and are ignored by Git. The 9 test cases require particular care because they may affect test precision, recall, and mAP. Existing YOLO evaluation metrics remain provisional until ground truth is reviewed under an appropriate evaluation policy.

## Local validation records

- [`DATASET_INSPECTION_REPORT.md`](../DATASET_INSPECTION_REPORT.md)
- [`reports/yolo_dataset_inspection.md`](../reports/yolo_dataset_inspection.md)
- [`reports/yolo_dataset_verification.json`](../reports/yolo_dataset_verification.json)
- [`reports/yolo/annotation_audit/audit_report.md`](../reports/yolo/annotation_audit/audit_report.md)
- [`reports/yolo/annotation_audit/HUMAN_REVIEW_INSTRUCTIONS.md`](../reports/yolo/annotation_audit/HUMAN_REVIEW_INSTRUCTIONS.md)
