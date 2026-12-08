# Installation and Local Use

## Requirements

- Python 3.12 is the environment used for project verification.
- macOS CPU execution is supported. The verified machine was Intel x86_64; other platforms may resolve different PyTorch wheels and are not verified here.
- Git and the project repository.
- Original datasets are needed for data exploration, preprocessing, and training, but not for single-image inference when the checked-in best checkpoints are present.

## Create the environment

```bash
git clone https://github.com/purans07/Aerial-Object-Classification-Detection.git
cd Aerial-Object-Classification-Detection
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`requirements.txt` includes an Intel macOS PyTorch/TorchVision wheel pair and broader version constraints for other platforms. No global/system Python installation is changed by these commands.

## Dataset placement

To use preprocessing, dataset exploration, or YOLO validation/training, obtain the datasets and place their extracted folders at the repository root:

```text
<repository-root>/classification_dataset/
<repository-root>/object_detection_Dataset/
```

Dataset sources and licensing details are not supplied by this repository. See [`dataset_guide.md`](dataset_guide.md) before changing local paths. Do not commit dataset images or labels.

## Start the application

From the repository root with `.venv` active:

```bash
python -m streamlit run app.py
```

Open the local address printed by Streamlit, normally `http://localhost:8501`. The app uses CPU inference and the saved best checkpoints below:

```text
models/mobilenet_v2/best_model.pth
models/yolo/phase5_yolo26n_cpu/weights/best.pt
```

The Overview, Model Performance, and Reports pages also read saved reports/figures from `reports/`. Dataset Explorer and Annotation Review require the local dataset and audit files.

## Test the project

```bash
source .venv/bin/activate
python -m pytest -q
```

The latest recorded full-suite result is 47 passed, with two third-party protobuf deprecation warnings. The suite does not require running full-dataset training.

## Troubleshooting

- **Checkpoint missing:** check that the repository clone contains the best model checkpoint files under `models/`.
- **Dataset unavailable:** the datasets are intentionally excluded from Git; use the separate dataset setup instructions and validate the local tree.
- **No GPU:** CPU is the supported verified path; inference may take longer.
- **Browser upload automation:** Streamlit AppTest does not operate the native browser file chooser. Verify real browser upload/download manually if needed; do not interpret route-render tests as a successful browser upload.
