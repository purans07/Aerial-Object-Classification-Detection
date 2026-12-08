# Aerial Object Classification & Detection

**AerialVision AI**<br>
*AI-Powered Aerial Image Classification and Object Detection Platform*

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/downloads/release/python-3120/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![PyTorch](https://img.shields.io/badge/ML-PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Repository](https://img.shields.io/github/last-commit/purans07/Aerial-Object-Classification-Detection)](https://github.com/purans07/Aerial-Object-Classification-Detection)

This Labmentix internship project provides two local computer-vision workflows for aerial imagery: classify an image as **Bird** or **Drone**, and detect Bird/Drone objects with bounding boxes. A Streamlit application brings inference, dataset exploration, model evaluation, report access, and human review of questionable YOLO labels into one workspace.

> **Evaluation caveat:** YOLO26n test results are provisional. The 224-image test split contains nine empty annotation files, and all 81 empty labels in the dataset remain pending human review. No AI screening decision has been accepted as a human annotation.

## Contents

- [Application Screenshots](#application-screenshots)
- [Project overview](#project-overview)
- [Features](#features)
- [Architecture](#architecture)
- [Technology stack](#technology-stack)
- [Datasets](#datasets)
- [Models and measured results](#models-and-measured-results)
- [Installation](#installation)
- [Configure local datasets](#configure-local-datasets)
- [Run AerialVision AI](#run-aerialvision-ai)
- [Run tests](#run-tests)
- [Human annotation review](#human-annotation-review)
- [Project workflow](#project-workflow)
- [Limitations and future work](#limitations-and-future-work)
- [Repository structure](#repository-structure)
- [Project information](#project-information)

## Application Screenshots

These screenshots show the AerialVision AI interface and its current dataset and evaluation views. Select an image to open it at full size.

| Overview | Image classification |
|:---:|:---:|
| [![AerialVision AI overview dashboard](docs/screenshots/01-overview.png)](docs/screenshots/01-overview.png)<br><sub>Dataset totals, split summaries, review progress, and model availability.</sub> | [![Bird and Drone image classification page](docs/screenshots/02-classification.png)](docs/screenshots/02-classification.png)<br><sub>Upload an image for MobileNetV2 Bird/Drone classification.</sub> |
| Object detection | Annotation review |
| [![YOLO26n object detection page](docs/screenshots/03-object-detection.png)](docs/screenshots/03-object-detection.png)<br><sub>Run YOLO26n inference and inspect detection settings and results.</sub> | [![YOLO annotation human review page](docs/screenshots/04-annotation-review.png)](docs/screenshots/04-annotation-review.png)<br><sub>Review empty-label cases with human decisions kept separate from AI screening.</sub> |
| Dataset explorer | Model performance |
| [![Classification and detection dataset explorer](docs/screenshots/05-dataset-explorer.png)](docs/screenshots/05-dataset-explorer.png)<br><sub>Explore image counts, class balance, and dataset splits.</sub> | [![Saved model evaluation dashboard](docs/screenshots/06-model-performance.png)](docs/screenshots/06-model-performance.png)<br><sub>View saved classification metrics, curves, and confusion matrices.</sub> |

Model status and metrics are documented in [Models and measured results](#models-and-measured-results). YOLO26n test metrics remain provisional while the empty test annotations await human review. See [`docs/screenshots/README.md`](docs/screenshots/README.md) for capture and privacy guidance for other pages.

## Project overview

Aerial images can contain small objects, changing viewpoints, and cluttered backgrounds. This project explores two related but distinct tasks:

1. **Image classification** assigns one label to a complete image: Bird or Drone.
2. **Object detection** finds zero or more objects in an image and returns a class and bounding box for each detection.

Classification provides a simple whole-image decision. Detection adds object location and can return multiple objects. Both workflows accept a user image in the local application and run using saved checkpoints on CPU. They complement each other, but their metrics are not directly comparable because they measure different tasks.

## Features

### Implemented

- Nine-section Streamlit workspace: Overview, Classification, Object Detection, Annotation Review, Dataset Explorer, Model Performance, Prediction History, Reports, and Settings.
- JPG, JPEG, and PNG upload validation, RGB conversion, local inference, and a 15 MB upload limit.
- MobileNetV2 Bird/Drone classification with per-class probabilities and confidence.
- YOLO26n detections with class, confidence, box coordinates, annotated preview, and PNG download.
- Session-only prediction history (up to 50 entries); history and image previews are not written to disk.
- Dataset split, class, image-dimension, and YOLO annotation exploration using local data and saved figures.
- Human review queue for the 81 empty YOLO label files. Review decisions and corrected label copies are stored separately from the source dataset.
- Saved evaluation reports, figures, training histories, and model availability summaries.
- CPU-compatible inference and training scripts.

### Partially verified in a live browser

Automated tests cover the route rendering and the real-image inference/render/download helpers. Live browser navigation and responsive layouts were inspected. The native browser file chooser did not register a local upload during browser automation, so the full browser upload-to-download interaction has **not** been verified end to end. AppTest and backend inference tests are not presented as proof of that browser interaction. See [`PROJECT_STATUS.md`](PROJECT_STATUS.md) for the verification record.

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit application]
    UI --> UP[Image upload and file validation]
    UP --> RGB[Decode, EXIF orientation, RGB conversion]
    RGB --> TASK{Selected workflow}
    TASK -->|Classification| PRE[224 px MobileNetV2 evaluation transform]
    PRE --> MOB[Saved MobileNetV2 checkpoint]
    MOB --> CLS[Bird or Drone probabilities]
    TASK -->|Detection| YOLO[Saved YOLO26n checkpoint]
    YOLO --> DET[Class, confidence, bounding boxes]
    CLS --> OUT[Results and session history]
    DET --> OUT
    DET --> PNG[Annotated preview and PNG download]
    DATA[Local datasets] --> EXP[Dataset inspection and exploration]
    DATA --> REVIEW[81-case human annotation queue]
    REVIEW --> CORR[Human-confirmed copies by split]
    DATA -. source images and labels stay read-only .-> REVIEW
    REPORTS[Saved evaluation and audit reports] --> UI
```

The full component and data-flow description is in [`docs/architecture.md`](docs/architecture.md).

## Technology stack

The list below reflects project dependencies and implementation imports; it does not imply that every library is required by every page.

| Technology | Use in this project |
|---|---|
| Python 3.12 | Tested runtime and project scripts |
| Streamlit | Multipage local application and interactive controls |
| PyTorch | Custom CNN, MobileNetV2, checkpoint loading, and CPU inference |
| TorchVision | ImageNet MobileNetV2 weights and image transforms |
| Ultralytics | YOLO26n model loading, prediction, training, and validation |
| Pillow | Image decoding, RGB conversion, previews, and annotation images |
| OpenCV | Computer-vision dependency used by the detection stack |
| NumPy | Numeric support and deterministic seeding |
| Pandas | Tables and chart data in the application |
| Matplotlib | Training, evaluation, and dataset figures |
| PyYAML | Project and YOLO configuration files |
| JupyterLab | Dataset exploration notebook |
| pytest | Automated tests |

TensorFlow/Keras and scikit-learn are not direct dependencies in the current `requirements.txt` or application modules.

## Datasets

The original datasets are local-only and are **not committed to this repository**. The counts below come from the project’s dataset inspection and verification records.

### Classification dataset

| Split | Images |
|---|---:|
| Training | 2,662 |
| Validation | 442 |
| Testing | 215 |
| **Total** | **3,319** |

Classes are Bird and Drone. Dataset loading preserves the existing splits; preprocessing uses RGB images, a 224 × 224 model input, and the mapping Bird = 0, Drone = 1. Training augmentation is restricted to training samples.

Expected layout:

```text
classification_dataset/
├── train/{bird,drone}/
├── valid/{bird,drone}/
└── test/{bird,drone}/
```

### Object-detection dataset

| Split | Images |
|---|---:|
| Training | 2,728 |
| Validation | 448 |
| Testing | 224 |
| **Total** | **3,400** |

Expected layout:

```text
object_detection_Dataset/
├── train/{images,labels}/
├── valid/{images,labels}/
└── test/{images,labels}/
```

Each image is paired by basename with a `.txt` label file. Non-empty YOLO rows use `class_id x_center y_center width height`; coordinates and dimensions are normalized to `[0, 1]`. The checked configuration maps class ID 0 to `Bird` and class ID 1 to `drone`.

**Annotation caveat:** 81 labels are empty: 66 train, 6 validation, and 9 test. Empty files can represent real negative images or missing annotations. AI visual screening is context only. Human review is still 0/81, and no corrected labels are approved. The detection evaluation is provisional, especially because nine empty files are in the test split. See [`docs/dataset_guide.md`](docs/dataset_guide.md) and the audit reports under `reports/yolo/annotation_audit/`.

No dataset source URL or usage license is asserted here. Obtain the datasets and permissions independently; do not commit the original image or label folders.

## Models and measured results

Metrics below are copied from the saved evaluation JSON files. Classification and detection metrics describe different tasks. The YOLO figures are subject to the empty-label caveat above.

| Model | Task and status | Held-out test results |
|---|---|---|
| Custom CNN | Bird/Drone classification; 30 epochs completed | Accuracy 85.58%; macro precision 85.33%; macro recall 85.41%; macro F1 85.37% |
| MobileNetV2 | ImageNet-pretrained transfer learning; 15 epochs completed, best validation-loss checkpoint at epoch 14 | Accuracy 97.21%; macro precision 97.16%; macro recall 97.16%; macro F1 97.16% |
| YOLO26n | Bird/Drone object detection; six epochs completed | Precision 87.11%; recall 75.30%; mAP@50 82.16%; mAP@50–95 52.55% — **provisional** |

Classification tests each use the original 215-image test split. YOLO evaluation uses the original 224-image test split after model selection; the saved report records that test data was not used for training or selection. YOLO CPU inference was recorded at 33.22 ms/image with a 5.17 MiB best checkpoint.

The MobileNetV2 run was resumed after five completed epochs and then finished its 15-epoch target. Its training history, model configuration, evaluation, and checkpoint are present; it is **not incomplete** in the current repository. Details and per-class results are in [`docs/model_documentation.md`](docs/model_documentation.md) and the JSON reports under `reports/`.

## Installation

Python 3.12 is the project’s verified environment. The project was tested on an Intel macOS machine with CPU execution. The requirements file pins the Intel macOS PyTorch/TorchVision pair and uses compatible ranges on other platforms; those other platforms have not been validated in this environment.

```bash
git clone https://github.com/purans07/Aerial-Object-Classification-Detection.git
cd Aerial-Object-Classification-Detection
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The active test environment used Python 3.12.11, PyTorch 2.2.2, TorchVision 0.17.2, Ultralytics 8.4.226, Streamlit 1.60.0, and pytest 8.4.2. See [`docs/installation.md`](docs/installation.md) for platform notes, checkpoint requirements, and troubleshooting.

## Configure local datasets

The app’s saved inference checkpoints are in the repository. Training, preprocessing, and dataset-exploration workflows additionally require the original datasets to be obtained separately and placed at the expected project-root paths shown above.

- `config/config.yaml` contains the classification dataset root, image size, class mapping, and preprocessing/training settings.
- `config/detection.yaml` contains the verified YOLO split paths, class IDs, and class names.
- `config/yolo_training.yaml` contains the CPU-oriented detector training parameters.

The current app pages, data-exploration defaults, and MobileNetV2 training script expect the dataset folders beside `app.py`. The Custom CNN and YOLO training paths also read configuration values. Changing a YAML path alone does not redirect every app page. Keep the default locations, or update the relevant path constants/configuration together and validate them before data work. Do not change the original dataset files. Detailed setup is in [`docs/dataset_guide.md`](docs/dataset_guide.md).

## Run AerialVision AI

From the repository root with the virtual environment activated:

```bash
python -m streamlit run app.py
```

Open the local URL printed by Streamlit (normally [http://localhost:8501](http://localhost:8501)). The pages are:

| Page | Purpose |
|---|---|
| Overview | Local dataset counts, saved metrics, model availability, and review progress |
| Classification | MobileNetV2 Bird/Drone prediction and class probabilities |
| Object Detection | YOLO26n boxes, confidence values, annotated image, and PNG download |
| Annotation Review | Human decisions for the empty-label queue; corrections stay in separate split folders |
| Dataset Explorer | Split counts, class balance, annotations, samples, and dimensions |
| Model Performance | Saved evaluation summaries, training curves, per-class results, and confusion matrices |
| Prediction History | Session-local predictions and previews |
| Reports | Browse and download reports already present in the local repository |
| Settings | Default detection confidence and runtime information |

Classification and detection use the checkpoints included under `models/`. Inference is CPU-based; it does not train models. Image uploads remain local to the app process.

## Run tests

```bash
source .venv/bin/activate
python -m pytest -q
```

The current full suite result is **47 passed** (two third-party protobuf deprecation warnings). The suite covers preprocessing, model/checkpoint behavior, YOLO utilities, human-review utilities, Streamlit routes, and real-image inference workflows. See [`PROJECT_STATUS.md`](PROJECT_STATUS.md) for the latest verification record.

## Human annotation review

The audit identified 81 empty YOLO labels and paired each with an image. AI screening suggested possible missed objects in some images; it did not approve any label. The application’s review queue records a human decision, supports normalized YOLO box entry, validates class IDs and bounds, and saves confirmed copies under:

```text
reports/yolo/annotation_audit/corrected_labels/<split>/
```

The queue currently contains 66 train, 6 validation, and 9 test cases. **All 81 remain Pending; there are no human-confirmed negatives, missing-annotation corrections, or approved corrected label copies.** Original images and labels are read-only. Test-split annotations are kept separate. Because the nine empty test labels could affect measured precision, recall, and mAP, the current YOLO test metrics remain provisional.

## Project workflow

| Workstream | Status |
|---|---|
| Dataset inspection and preprocessing | Complete |
| Custom CNN training and classification evaluation | Complete |
| MobileNetV2 transfer learning and evaluation | Complete (15 epochs) |
| YOLO26n training and evaluation | Complete; metrics provisional pending human annotation review |
| Streamlit application and responsive UI | Implemented; native browser upload/download flow remains to be manually verified |
| Empty-annotation audit and review workflow | Prepared; human review not complete (0/81) |
| Phase 9 | Not started |

See [`docs/project_workflow.md`](docs/project_workflow.md) for phase details and artifacts.

## Limitations and future work

### Current limitations

- Training and inference were performed on CPU; this is slower than a supported GPU setup for larger experiments.
- The detector test set contains nine empty labels, and 81 empty labels overall remain pending human review. Detection metrics are provisional.
- Dataset paths and files are local prerequisites for training, preprocessing, and dataset exploration. The repository does not provide datasets, dataset download links, or dataset licensing claims.
- Live browser file selection/download was not completed by automation, despite automated upload/inference/render/download helper tests. Manually verify the browser workflow on the target machine.
- Model quality has been evaluated on the supplied held-out splits only; broader external generalization has not been established.
- No repository license file is present. Reuse rights for project materials and datasets should not be inferred from the absence of a license.

### Possible future improvements

- Complete human review of all 81 empty annotations, with priority on the nine test cases, then re-evaluate on a separately governed test set if labels change.
- Capture the remaining Prediction History, Reports, and Settings pages if a complete nine-page gallery is needed; crop or redact the local project directory in Settings before publishing.
- Verify upload, annotated PNG download, and session-history display in a normal browser session.
- Assess model generalization on additional independently sourced and appropriately licensed aerial imagery.

## Repository structure

```text
.
├── app.py
├── assets/                         # AerialVision logo
├── config/                         # Classification and YOLO configuration
├── docs/                           # Architecture, setup, data, model, and workflow guides
│   └── screenshots/                # Six application screenshots and capture guidance
├── models/                         # Small best inference checkpoints and run metadata
├── notebooks/                      # Dataset exploration notebook
├── pages/                          # Nine Streamlit destinations
├── reports/                        # Saved metrics, audit records, and figures
├── src/                            # Preprocessing, models, inference, validation, review
├── tests/                          # pytest suite
├── DATASET_INSPECTION_REPORT.md
├── PROJECT_STATUS.md
├── README.md
└── requirements.txt
```

Dataset directories, downloaded archives, virtual environments, caches, secrets, YOLO recovery weights, and audit contact sheets are excluded by `.gitignore`. The small best inference checkpoints used by the app are included.

## Project information

This is a Labmentix internship project. The application is branded AerialVision AI. No author biography, contact information, or license is asserted in this repository.
