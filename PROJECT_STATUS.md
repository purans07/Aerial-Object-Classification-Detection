# Project Status

**Current workstream:** AerialVision AI GitHub documentation and presentation
**Human annotation review:** Prepared; all 81 cases remain Pending. No human decisions or corrected labels are recorded.

## Dataset findings

- Classification dataset: 3,319 images. Train 2,662 (Bird 1,414; Drone 1,248), validation 442 (Bird 217; Drone 225), test 215 (Bird 121; Drone 94).
- Detection dataset: 3,400 images (train 2,728; validation 448; test 224). The counts differ from the project brief's detection totals.
- No corrupt images or unmatched detection pairs were found. All non-empty YOLO rows passed class and normalized-box checks.
- 81 empty YOLO labels appear to correspond to drone/drone-equipment images and are likely missing annotations. Review them before object-detection training. Original dataset files have not been modified.

## Environment

- macOS 15.8.3, Intel `x86_64`; system Python 3.14.0 was not modified.
- Project `.venv/` uses Python 3.12.11 and shares preinstalled packages from the existing Conda `dsai` environment.
- PyTorch 2.2.2, torchvision 0.17.2, pytest 8.4.2, Ultralytics 8.4.226, OpenCV 4.11.0, NumPy 1.26.4, Pillow 11.3.0, Matplotlib 3.10.0, PyYAML 6.0.3, TensorFlow 2.16.2, Keras 3.15.1.
- PyTorch CUDA and MPS are unavailable; all training and inference ran on CPU. `pip check` reported no broken requirements.

## Preprocessing and visualization

- Reused `src/data_preprocessing.py` for RGB conversion, 224×224 resizing, `[0,1]` normalization, Bird=0 / Drone=1 encoding, preserved splits, and training-only augmentation.
- `src/data_exploration.py`, `src/dataset_validation.py`, `src/utils.py`, `config/config.yaml`, corrected `config/detection.yaml`, and `notebooks/01_data_exploration.ipynb` remain available.
- Classification, YOLO paths/annotations, and preprocessing tests passed before Phase 3.

## Custom CNN

- `src/model.py`: four Conv-BN-ReLU-MaxPool-Dropout blocks with channels 32/64/128/256; adaptive average pooling; two-class head. Trainable parameters: **389,410**.
- `src/train_cnn.py`: CPU only, batch size 16, Adam learning rate 0.001, CrossEntropyLoss, seed 42, 30-epoch maximum, ReduceLROnPlateau, early-stopping patience 5, atomic checkpoints and resume support.
- `src/predict.py`: shared evaluation preprocessing, CPU inference mode, class probabilities/confidence, test metrics, classification report, and confusion-matrix generation.

## Actual training and evaluation

The run was initially interrupted during epoch 12, then resumed from the last complete checkpoint and finished epoch 30. Total recorded duration across both runs was **7,574.4 seconds (126.24 minutes)**. Early stopping did not trigger; the 30-epoch cap was reached.

- Best checkpoint by validation loss: epoch 30, validation loss **0.3945**, validation accuracy **83.03%**.
- Highest validation accuracy observed: **84.16%** at epoch 26.
- Held-out test accuracy: **85.58%** (184/215).
- Macro precision: **85.33%**; macro recall: **85.41%**; macro F1: **85.37%**.
- Per-class scores: Bird precision/recall/F1 **87.50% / 86.78% / 87.14%**; Drone **83.16% / 84.04% / 83.60%**.
- Confusion matrix, true rows and predicted columns (`Bird`, `Drone`): `[[105, 16], [15, 79]]`.
- `pytest -q`: **8 passed**. Tests cover pipeline, model output, checkpoint round-trip, prediction mapping/confidence, invalid images, and YOLO validation.

### Saved artifacts

- `models/custom_cnn/best_model.pth` — selected best-validation checkpoint (epoch 30).
- `models/custom_cnn/final_model.pth` — final epoch checkpoint.
- `models/custom_cnn/last_checkpoint.pth` — resumable training state.
- `models/custom_cnn/training_history.json` and `model_config.json`.
- `reports/custom_cnn_training_report.md`.
- `reports/custom_cnn_evaluation.json` and `reports/custom_cnn_classification_report.txt`.
- `reports/figures/custom_cnn_accuracy.png`, `custom_cnn_loss.png`, and `custom_cnn_confusion_matrix.png`.

Phase 3 classification is complete. Remaining data caveats apply to the future detection work: the 81 likely missing YOLO annotations and the detection split-count difference.

## Phase 4 — MobileNetV2 training and evaluation (2026-12-04)

- Inspected the prior four-epoch files: model weights loaded, but optimizer/scheduler/epoch state was absent, so the run could not be resumed. Those files were replaced only after the first complete epoch of the new run wrote an atomic recovery checkpoint.
- Loaded cached ImageNet pretrained weights; no new weight download was needed. Training used CPU, seed 42, batch size 8, Adam, CrossEntropyLoss, ReduceLROnPlateau, training-only augmentation, and the original train/validation/test splits.
- Added atomic per-epoch recovery in `src/mobilenet_recovery.py` and `--resume` support in `src/train_mobilenet.py`. A first run completed epochs 1–5; it resumed and completed epochs 6–15. No incomplete epoch was recorded.
- Selected checkpoint: epoch 14 by validation loss 0.0643 (validation accuracy 99.10%). The run reached its 15-epoch limit.
- Untouched test set: accuracy **97.21%** (209/215); macro precision **97.16%**, macro recall **97.16%**, macro F1 **97.16%**. Confusion matrix (true rows and predicted columns, Bird then Drone): `[[118, 3], [3, 91]]`.
- Per-class scores: Bird precision/recall/F1 **97.52% / 97.52% / 97.53%**; Drone **96.81% / 96.81% / 96.81%**.
- Recorded elapsed time across the two training sessions through plotting and test evaluation: **3,058.7 seconds (50.98 minutes)**. CPU-only.
- Model size: **2,226,434 total parameters**, **2,562 trainable parameters** (classifier; pretrained feature extractor frozen).
- Sample prediction loaded from the selected checkpoint: a test Bird image predicted **Bird** at **97.36%** confidence.
- Verification: Python compilation passed; full pytest suite **14 passed**. Checkpoint load and prediction succeeded.

### MobileNetV2 artifacts

- `models/mobilenet_v2/best_model.pth` — best validation-loss checkpoint, epoch 14.
- `models/mobilenet_v2/final_model.pth` — final completed epoch, epoch 15.
- `models/mobilenet_v2/last_checkpoint.pth` — resumable checkpoint, epoch 15, with optimizer and scheduler state.
- `models/mobilenet_v2/training_history.json` and `model_config.json`.
- `reports/mobilenet_evaluation.json`, `reports/mobilenet_classification_report.txt`.
- `reports/figures/mobilenet_accuracy.png`, `mobilenet_loss.png`, and `mobilenet_confusion_matrix.png`.
- `reports/model_comparison.md` compares both classifiers using saved results.

Phase 4 classification is complete. No YOLO training or Streamlit deployment was started. Original datasets and Custom CNN artifacts were not modified. The 81 likely missing YOLO annotations and detection split-count difference remain documented for the future detection phase.


## Phase 5 — YOLO26n detection (2026-12-05)

- Dataset report: 3,400 matched images/labels (train 2,728, valid 448, test 224), zero corrupt images, unmatched pairs, invalid rows, or exact cross-split duplicates. 4,859 structurally valid boxes.
- The original `object_detection_Dataset/data.yaml` has incorrect relative paths; project `config/detection.yaml` supplies verified paths and the original was left unchanged.
- Used pretrained Ultralytics YOLO26n, CPU, 320px, batch 8, six completed epochs, early-stopping patience 3, seed 42. Training time was 2,506.5 seconds (41.8 minutes).
- Best checkpoint: `models/yolo/phase5_yolo26n_cpu/weights/best.pt`; latest checkpoint: `.../last.pt`.
- Test metrics on 224 images: precision 0.8711, recall 0.7530, mAP@50 0.8216, mAP@50–95 0.5255. Bird P/R/mAP50/mAP50–95: 0.8587/0.6102/0.7332/0.4540. Drone: 0.8836/0.8958/0.9100/0.5971. Confusion matrix generated by Ultralytics. CPU inference 33.22 ms/image; best checkpoint 5.17 MiB.
- **Caveat:** 81 empty labels appear likely to contain targets, including 9 in the test split. Metrics are provisional; no original labels were modified.
- Reports: `reports/yolo/evaluation.json`, `evaluation_report.md`, `detection_report.txt`, `reports/yolo_dataset_inspection.md`, and `reports/yolo_dataset_verification.json`. Visuals and prediction images are in `reports/figures/yolo/`.


## Phase 6 — Streamlit application (2026-12-05)

- Implemented a Streamlit home page and three pages: Image Classification, Object Detection, and Model Comparison.
- Classification loads the existing `models/mobilenet_v2/best_model.pth` checkpoint on CPU, uses the existing MobileNetV2 architecture and ImageNet evaluation transform, and displays class confidence/probabilities.
- Detection loads existing `models/yolo/phase5_yolo26n_cpu/weights/best.pt`, supports a confidence slider, annotated/original images, class counts, confidence/coordinates, and in-memory PNG download.
- Prediction history is session-scoped and capped at 50 entries. Detection history is visible in a session expander, supports confidence dictionaries from classification and score lists from detection, and repeat Streamlit reruns for the same upload/settings do not duplicate the entry. Uploads are limited to 15 MB; invalid image data is handled with a UI error. No uploads are sent externally.
- Model comparison reads saved evaluation JSON; classification accuracy and detection metrics are separate, and the YOLO caveat is displayed.
- Dependencies include Streamlit; project `.streamlit/config.toml` limits uploads to 15 MB and disables usage stats.
- Verified in Python 3.12.11 environment with Streamlit 1.60.0, PyTorch 2.2.2, torchvision 0.17.2, and Ultralytics 8.4.226.
- Latest verification (2026-12-07): the current detection page loaded in Chrome at `http://127.0.0.1:8502/Object_Detection`, and its uploader, confidence slider, and empty state rendered. The browser-control session could not open/register a native file selection, so browser upload, annotated-image download, and rendered session history remain unverified. Start the app locally for manual verification.
- Automated real-image workflow now exercises an untouched test JPG through file validation/RGB decoding, actual CPU YOLO26n inference, bounding-box records, annotated-image rendering, PNG encode/readback, and session history de-duplication. Synthetic tests cover valid PNG handling, empty detections, PNG output, and unsupported/corrupt uploads. These automated checks do not substitute for browser upload/download verification.
- Latest checks: `pytest -q`: **32 passed** (two dependency deprecation warnings); `python -m compileall -q app.py src pages tests`: passed. Mixed-session history rendering is covered for MobileNetV2 confidence dictionaries and YOLO confidence lists. The earlier Streamlit `AppTest` home-page smoke check remains recorded above as no exceptions and three navigation links.

### Phase 6 files

- `app.py`; `pages/1_Image_Classification.py`, `pages/2_Object_Detection.py`, `pages/3_Model_Comparison.py`.
- `src/app_utils.py`, `src/inference.py`; `tests/test_streamlit_app.py`; `.streamlit/config.toml`.
- README installation, launch, feature, metric, and limitation instructions updated.

### Remaining limitation

The detector test metrics are provisional because 81 YOLO label files remain empty and nine are in the test split. The original datasets and all trained checkpoints were preserved.

## AerialVision AI UI/UX redesign (2026-12-08)

- Replaced the starter home page with a branded Overview dashboard and sectioned sidebar navigation: Overview, Classification, Object Detection, Annotation Review, Dataset Explorer, Model Performance, Prediction History, Reports, and Settings.
- Added a shared responsive design system with midnight navy navigation, readable selected state, light workspace, blue actions, consistent typography, cards, borders, and narrow-screen layout rules. Visible page labels use text and Material icons instead of emoji.
- Reworked classification and detection workspaces while preserving the existing MobileNetV2 and YOLO26n loaders, CPU inference, upload validation, and annotated PNG download.
- Added Dataset Explorer from extracted dataset folders, existing visualization files, and saved YOLO annotation verification data.
- Model Performance reads only the saved evaluation JSON and figures. Missing reports display as unavailable; YOLO metrics retain the provisional warning.
- Added a session history page with model filters and compact preview images. History remains in memory, capped at 50 entries, and is not written to disk.
- Added reports browse/download and a supported detection confidence default. Theme switching and cross-task model selection are identified as unsupported.
- Annotation Review now includes split/status filters, previous/next navigation, image zoom, a read-only source label, review history, validated coordinate entry, and confirmation before replacing/removing a separate corrected annotation. Decisions remain human-entered; AI screening is context only.
- Declared pandas directly in `requirements.txt`; no package was installed during this change. No model training, architecture, checkpoints, evaluation reports, or original dataset files were modified.
- Python compilation passed. Streamlit AppTest rendered all nine routes with no exceptions. Final full suite: **47 passed**, with two third-party protobuf deprecation warnings.
- Live Chrome verification covered the Overview, Classification, Object Detection empty state, Model Performance, and Annotation Review pages. Overview was checked at desktop, tablet, and mobile widths; Annotation Review was also checked at mobile width. The page content reflowed without clipping in the captured mobile review view.
- Browser upload/download was not completed: Chrome automation could not use the native file chooser because local file access is disabled for the browser extension. AppTest route checks and backend inference tests do not prove the live upload/download flow. Enable the extension's local file URL access and manually verify Object Detection upload, annotated preview, PNG download, and Prediction History before claiming that flow is browser-verified.

## GitHub documentation and presentation (2026-12-08)

- Reworked `README.md` with a project overview, features and verification status, technology stack, architecture diagram, dataset structures/counts, actual model evaluations, installation and launch instructions, test instructions, annotation-review state, workflow phases, limitations, and an accurate repository tree.
- Added `docs/architecture.md`, `docs/installation.md`, `docs/dataset_guide.md`, `docs/model_documentation.md`, and `docs/project_workflow.md` based on the current source tree, configuration, saved checkpoints, training histories, and evaluation reports.
- Added `docs/screenshots/README.md` with the page-by-page screenshot checklist and manual capture instructions. Live page screenshots were inspected in browser, but the browser-control tool did not provide a supported export into repository image files; no screenshot binaries are claimed. The Settings view exposes the local project path and must be cropped or redacted before a public screenshot is saved.
- Confirmed MobileNetV2 history has 15 completed epochs and a saved test report. YOLO26n is trained/evaluated for six epochs; its test metrics are provisional because the empty annotation review remains 0/81.
- Latest full suite before this documentation-only work: **47 passed**, with two protobuf deprecation warnings. Documentation verification and a fresh full-suite run follow these edits.
- No dataset, model, checkpoint, ML source, or evaluation artifact was changed for this documentation work. Phase 9 remains not started; Phase 8 human review is not complete.
