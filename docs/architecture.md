# AerialVision AI Architecture

## Runtime flow

```mermaid
flowchart LR
    User[User] --> App[Streamlit multipage app]
    App --> Upload[Image uploader]
    Upload --> Validate[Validate extension, size, and image bytes]
    Validate --> RGB[EXIF correction and RGB PIL image]
    RGB --> Choice{Page selected}
    Choice -->|Classification| Transform[ImageNet resize, crop, tensor, normalization]
    Transform --> Mobile[MobileNetV2 two-class checkpoint]
    Mobile --> ClassResult[Bird/Drone probabilities and confidence]
    Choice -->|Detection| Yolo[Ultralytics YOLO26n checkpoint]
    Yolo --> DetectionResult[Boxes, class IDs, names, and confidence]
    DetectionResult --> Overlay[Annotated image preview]
    Overlay --> Download[In-memory PNG download]
    ClassResult --> History[Session-state prediction history]
    DetectionResult --> History

    Datasets[Local classification and YOLO datasets] --> Explorer[Dataset Explorer and validation]
    Datasets --> Review[Human annotation review queue]
    Review --> Corrected[Human-approved YOLO copies, separated by split]
    Review -. source images and source labels are read-only .-> Datasets
    Reports[Saved evaluations, figures, and audit files] --> App
```

## Components

| Component | Implementation |
|---|---|
| Application entry point | `app.py` defines Streamlit native navigation and applies the shared styles in `src/ui_components.py`. |
| User interface | `pages/0_Overview.py` through `pages/8_Settings.py`. |
| Upload handling | `src/app_utils.py` validates the upload, decodes it using Pillow, creates preview bytes, and formats session history. |
| Classification | `src/inference.py` loads `models/mobilenet_v2/best_model.pth` on CPU and calls the MobileNetV2 ImageNet evaluation transform. |
| Detection | `src/inference.py` and `src/yolo_pipeline.py` load `models/yolo/phase5_yolo26n_cpu/weights/best.pt`, run Ultralytics prediction, and map boxes into result records. |
| Annotation review | `src/yolo_human_review.py` validates reviewer choices/YOLO boxes and writes only separate corrected copies under the audit directory. |
| Dataset and reports | `src/dataset_validation.py`, `src/data_exploration.py`, `config/`, and saved files under `reports/`. |

## Image flows

### Classification

The uploader accepts JPG, JPEG, and PNG files up to the configured 15 MB limit. The uploaded bytes are validated and converted to an EXIF-corrected RGB PIL image. The classifier applies the MobileNetV2 ImageNet evaluation transform, including resize, center crop, conversion to a tensor, and ImageNet mean/std normalization. CPU inference returns two-class softmax probabilities, a predicted label, and confidence. The UI keeps a small preview in the current Streamlit session.

### Object detection

The same upload validation and RGB decoding is used. Ultralytics runs the saved YOLO26n checkpoint on CPU. The result adapter exposes class ID/name, confidence, and pixel-coordinate bounding boxes. Ultralytics renders the overlay; the application displays the image and provides a PNG download generated in memory. The original upload is not rewritten.

### Dataset exploration and annotation review

Dataset tools read the extracted folders and saved audit/verification reports. The annotation review queue starts with 81 pending cases. A person chooses a decision; AI screening is context only. Confirmed annotation copies are written under `reports/yolo/annotation_audit/corrected_labels/<split>/`. Source image and label folders are not written by the review workflow.

## State and storage

- Model checkpoints and existing evaluation reports are local project artifacts.
- Prediction history and image previews live in Streamlit session state and are not persisted to disk.
- Human annotation decisions are persisted to the audit CSV; corrected YOLO files are written separately from the source dataset.
- There is no remote inference service, API, or database in this implementation.
