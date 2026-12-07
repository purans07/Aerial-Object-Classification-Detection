# Aerial Object Classification & Detection

A CPU-friendly computer-vision project for classifying aerial images as **Bird** or **Drone** and detecting those objects with bounding boxes. Phases 1–6 are implemented: dataset inspection, preprocessing, Custom CNN, MobileNetV2, YOLO26n, and a Streamlit dashboard.

## Application features

- **Image Classification:** MobileNetV2 returns the predicted class, confidence, and Bird/Drone probabilities.
- **Object Detection:** YOLO26n returns bounding boxes, class labels, confidence values, object counts, original/annotated views, and a PNG download.
- **Model Comparison:** Displays measured classification and detection results in separate sections.
- **Session history:** Keeps recent predictions in the current Streamlit session only (maximum 50 entries).
- Images stay on this machine; the app does not send uploads to an external service. Image uploads are limited to 15 MB.

## Project structure

```text
app.py                          Streamlit home page and navigation
pages/                          Classification, detection, comparison pages
src/app_utils.py                Upload validation, PNG downloads, session history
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

Open [http://localhost:8501](http://localhost:8501). Use the sidebar or home-page links to navigate among Image Classification, Object Detection, and Model Comparison.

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

The annotation image download is generated in memory. A detection result with no boxes is shown as an informational message.

## Model comparison and measured metrics

Classification and detection metrics measure different tasks and are presented separately.

| Model | Metric | Held-out test result |
|---|---|---:|
| Custom CNN | Accuracy | 85.58% |
| MobileNetV2 | Accuracy | 97.21% |
| MobileNetV2 | Macro F1 | 97.16% |
| YOLO26n | Precision / Recall | 87.11% / 75.30% |
| YOLO26n | mAP@50 / mAP@50–95 | 82.16% / 52.55% |

The YOLO26n results use the 224-image test split, average CPU inference of 33.22 ms/image, and a 5.17 MiB best checkpoint. Detailed results are in `reports/custom_cnn_evaluation.json`, `reports/mobilenet_evaluation.json`, and `reports/yolo/evaluation.json`.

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

Streamlit test harness checks and partial live-browser verification are recorded in `PROJECT_STATUS.md`. The app routes rendered, but the browser upload/download flow still needs a manual check.


### Live verification status

The home, classification, and model-comparison routes were verified in Chrome. The classification page produced Bird at 97.4% confidence from a held-out sample. Direct CPU model checks produced a YOLO26n Drone detection with a 74.7% score and a valid annotated image. The live browser file chooser did not register the detection sample, so browser upload, download-button interaction, and history after a browser upload remain pending. For manual verification, launch the app using the command above, open Object Detection, upload a local JPG/PNG, verify the annotated preview and detections, click Download annotated image, then confirm the recent prediction is recorded in the current session.
