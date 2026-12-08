# AerialVision AI — Aerial Object Classification & Detection

A CPU-friendly computer-vision project for classifying aerial images as **Bird** or **Drone** and detecting those objects with bounding boxes. The local Streamlit application is branded **AerialVision AI — Aerial Intelligence & Object Detection Platform**.

## Application features

- **Overview:** Actual dataset counts, model availability, saved test metrics, review progress, and quick actions.
- **Classification:** MobileNetV2 returns the predicted class, confidence, and Bird/Drone probabilities.
- **Object Detection:** YOLO26n returns boxes, class labels, confidence values, object counts, original/annotated previews, and a PNG download.
- **Annotation Review:** Full-resolution source image, read-only source label, filters, navigation, validated box entry, and separate corrected-label storage. No AI result is auto-approved.
- **Dataset Explorer:** Live split/class counts, empty-label and annotation counts, dataset samples, and image-dimension visualizations.
- **Model Performance:** Saved evaluation metrics, confusion matrices, and training curves for Custom CNN, MobileNetV2, and YOLO26n.
- **Prediction History:** Up to 50 session-local events with compact previews; history is not persisted to disk.
- **Reports:** Browse/download existing dataset, preprocessing, classification, detection, and annotation-review reports.
- **Settings:** Configure the default detection confidence threshold and review environment information.
- Images stay on this machine; the app does not send uploads to an external service. Image uploads are limited to 15 MB.

## Project structure

```text
app.py                          Streamlit home page and navigation
pages/                          Overview and eight task-specific workspaces
src/app_utils.py                Upload validation, PNG downloads, session history
src/ui_components.py            Shared design system and measured dataset counts
src/inference.py                CPU model loading and inference adapters
src/mobilenet_model.py          Existing MobileNetV2 architecture/preprocessing
src/yolo_pipeline.py            Existing YOLO model and result helpers
models/custom_cnn/              Existing Custom CNN checkpoints
models/mobilenet_v2/            Existing MobileNetV2 checkpoints
models/yolo/phase5_yolo26n_cpu/ Existing YOLO26n checkpoints and training logs
reports/                        Evaluation JSON, Markdown, and figures
config/                         Model and dataset configuration
```

## Environment setup

Create a Python 3.12 virtual environment. On CPU-only systems, install dependencies from the project requirements:

```bash
git clone https://github.com/purans07/Aerial-Object-Classification-Detection.git
cd Aerial-Object-Classification-Detection
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Streamlit 1.60.0, PyTorch 2.2.2, torchvision 0.17.2, Ultralytics 8.4.226, Pillow, and Matplotlib were available in the verified environment. `requirements.txt` includes the Streamlit dependency and Intel-compatible PyTorch pins.

## Launch the application

```bash
source .venv/bin/activate
python -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501). Navigate from the dark navy sidebar: Overview, Classification, Object Detection, Annotation Review, Dataset Explorer, Model Performance, Prediction History, Reports, and Settings.

The original datasets are not stored in this repository. Place the extracted `classification_dataset/` and `object_detection_Dataset/` folders in the project root before running preprocessing or YOLO dataset validation. Best inference checkpoints are included; training history and evaluation reports are also provided.

## Use image classification

1. Open **Image Classification**.
2. Upload a JPG, JPEG, or PNG image smaller than 15 MB.
3. The app loads `models/mobilenet_v2/best_model.pth` on CPU and applies the same MobileNetV2 ImageNet resize, center crop, and normalization used for validation/test inference.
4. Review the prediction, confidence, and both class probabilities.

The MobileNetV2 checkpoint is loaded once per Streamlit process via `st.cache_resource`; no training or weight changes occur.

## Use object detection

1. Open **Object Detection**.
2. Upload an aerial JPG, JPEG, or PNG and adjust the confidence threshold.
3. The app loads `models/yolo/phase5_yolo26n_cpu/weights/best.pt` on CPU.
4. Review original and annotated images, Bird/Drone counts, labels, confidence, and box coordinates.
5. Select **Download annotated image** to save a PNG.

The annotation image download is generated in memory. A detection result with no boxes is shown as an informational message. Prediction history keeps a small preview in session memory only.

## Model comparison and measured metrics

Classification and detection metrics measure different tasks and are presented separately.

| Model | Metric | Held-out test result |
|---|---|---:|
| Custom CNN | Accuracy | 85.58% |
| MobileNetV2 | Accuracy | 97.21% |
| MobileNetV2 | Macro F1 | 97.16% |
| YOLO26n | Precision / Recall | 87.11% / 75.30% |
| YOLO26n | mAP@50 / mAP@50–95 | 82.16% / 52.55% |

The YOLO26n results use the 224-image test split, average CPU inference of 33.22 ms/image, and a 5.17 MiB best checkpoint. Detection metrics are provisional because the test split contains nine empty labels. Detailed results are in `reports/custom_cnn_evaluation.json`, `reports/mobilenet_evaluation.json`, and `reports/yolo/evaluation.json`. The app reads saved reports and does not run evaluation from the UI.

## Datasets and limitations

- Classification set: 3,319 images (train 2,662; validation 442; test 215), Bird=0 and Drone=1.
- Detection set: 3,400 images (train 2,728; validation 448; test 224). The split totals differ from the project brief.
- **81 YOLO label files are empty** (66 train, 6 validation, 9 test). Prior visual screening suggests some images may contain unlabeled objects. Detection metrics are therefore **provisional** until the annotations are reviewed. The app does not alter annotations.

See `DATASET_INSPECTION_REPORT.md`, `reports/yolo_dataset_inspection.md`, and `PROJECT_STATUS.md` for audit details. The dashboard's Custom CNN metric is a saved benchmark; interactive image classification currently uses MobileNetV2.

## Verification

Run the full test suite with:

```bash
source .venv/bin/activate
pytest -q
```

The full automated route smoke test uses Streamlit AppTest to render all nine destinations. For actual file uploads, see the manual workflow below; AppTest does not drive the browser's file chooser.


### Live verification status

The redesign uses a shared responsive CSS system and native Streamlit navigation. The 47-test suite and AppTest cover all nine routes; live Chrome checks covered Overview, Classification, the Object Detection empty state, Model Performance, and Annotation Review. Overview was viewed at desktop, tablet, and mobile widths, and Annotation Review was viewed at mobile width. The automated layout review showed the mobile review content reflowing cleanly.

Chrome automation could not select a local image because the browser extension does not currently have file URL access. Consequently, live browser upload, annotated-image download, and history-after-upload remain unverified; AppTest and backend inference tests are not substitutes for this manual interaction. To finish that check, enable **Allow access to file URLs** in the ChatGPT browser extension settings, upload a local JPG/PNG on Object Detection, inspect the annotated preview, download the PNG, and confirm the event appears under Prediction History.

### Human annotation review status

The separate queue currently contains 81 entries (66 train, 6 validation, 9 test), all Pending. No human decisions or corrected labels are recorded. AI visual screening is context only. The review interface writes approved annotations beneath `reports/yolo/annotation_audit/corrected_labels/<split>/`; the original dataset remains read-only. Detection test metrics remain provisional until human review addresses the nine empty test labels.
