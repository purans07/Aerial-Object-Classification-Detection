"""Reusable CPU prediction and held-out evaluation for a saved CustomCNN."""
from __future__ import annotations
import json
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps
from torchvision import transforms

from src.data_preprocessing import INDEX_TO_CLASS, make_dataloader
from src.model import CustomCNN
from src.utils import PROJECT_ROOT, load_yaml

DISPLAY_NAMES = {0: "Bird", 1: "Drone"}

def _atomic_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")
    tmp.replace(path)


def _read_checkpoint(checkpoint_path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location="cpu")
    if "model_state_dict" not in checkpoint:
        raise ValueError(f"Not a CustomCNN checkpoint: {path}")
    return checkpoint, checkpoint.get("model_config", {})


def _model_from_checkpoint(checkpoint_path: str | Path) -> CustomCNN:
    checkpoint, cfg = _read_checkpoint(checkpoint_path)
    model = CustomCNN(num_classes=int(cfg.get("num_classes", 2)),
                      channels=tuple(cfg.get("channels", (32, 64, 128, 256))),
                      block_dropout=float(cfg.get("block_dropout", 0.1)),
                      head_dropout=float(cfg.get("head_dropout", 0.35)))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to("cpu").eval()
    return model


def preprocess_image(image: str | Path | Image.Image, image_size: int = 224) -> torch.Tensor:
    """Convert an image path or PIL image to a normalized CHW CPU float tensor."""
    try:
        if isinstance(image, Image.Image):
            rgb = ImageOps.exif_transpose(image).convert("RGB")
        else:
            path = Path(image).expanduser()
            with Image.open(path) as opened:
                rgb = ImageOps.exif_transpose(opened).convert("RGB")
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
        ])
        return transform(rgb).unsqueeze(0)
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(f"Could not load a valid image from {image!r}: {exc}") from exc


def predict_image(image: str | Path | Image.Image, checkpoint_path: str | Path,
                  image_size: int = 224) -> dict[str, Any]:
    """Predict one image. Confidence and per-class probabilities are percentages."""
    model = _model_from_checkpoint(checkpoint_path)
    tensor = preprocess_image(image, image_size=image_size)
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor), dim=1)[0]
    predicted_index = int(probabilities.argmax())
    mapped = {DISPLAY_NAMES.get(i, INDEX_TO_CLASS.get(i, str(i))): float(probabilities[i]) * 100
              for i in range(probabilities.numel())}
    return {
        "predicted_class": DISPLAY_NAMES.get(predicted_index, INDEX_TO_CLASS.get(predicted_index, str(predicted_index))),
        "predicted_index": predicted_index,
        "confidence_percent": float(probabilities[predicted_index]) * 100,
        "probabilities_percent": mapped,
    }


def _classification_metrics(y_true: list[int], y_pred: list[int]) -> tuple[dict[str, Any], str]:
    names = ["Bird", "Drone"]
    matrix = [[0, 0], [0, 0]]
    for actual, predicted in zip(y_true, y_pred):
        matrix[actual][predicted] += 1
    rows = {}
    for class_id, name in enumerate(names):
        tp = matrix[class_id][class_id]
        fp = sum(matrix[row][class_id] for row in range(2) if row != class_id)
        fn = sum(matrix[class_id][col] for col in range(2) if col != class_id)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows[name] = {"precision": precision, "recall": recall, "f1_score": f1,
                      "support": sum(matrix[class_id])}
    total = len(y_true)
    accuracy = sum(matrix[i][i] for i in range(2)) / total if total else 0.0
    macro = {key: sum(rows[n][key] for n in names) / 2 for key in ("precision", "recall", "f1_score")}
    report = {"accuracy": accuracy, "macro_average": macro, "per_class": rows,
              "confusion_matrix": matrix, "class_names": names, "total_samples": total}
    text = ["Classification Report", "", f"{'Class':<12}{'Precision':>12}{'Recall':>12}{'F1-score':>12}{'Support':>10}"]
    for name in names:
        row = rows[name]
        text.append(f"{name:<12}{row['precision']:>12.4f}{row['recall']:>12.4f}{row['f1_score']:>12.4f}{row['support']:>10}")
    text += [f"{'Accuracy':<12}{accuracy:>36.4f}{total:>10}",
             f"{'Macro avg':<12}{macro['precision']:>12.4f}{macro['recall']:>12.4f}{macro['f1_score']:>12.4f}{total:>10}"]
    return report, "\n".join(text) + "\n"


def evaluate_checkpoint(checkpoint_path: str | Path, config_path: str | Path | None = None,
                        batch_size: int | None = None) -> dict[str, Any]:
    """Evaluate best checkpoint once on the original, unaugmented test split."""
    if config_path is None:
        config_path = PROJECT_ROOT / "config" / "config.yaml"
    config_path = Path(config_path).expanduser().resolve()
    config = load_yaml(config_path)
    classification = config.get("classification", {})
    data_path = Path(classification["dataset_root"])
    data_root = data_path if data_path.is_absolute() else (config_path.parent / data_path).resolve()
    training = config.get("training", {})
    image_size = int(classification.get("image_size", 224))
    loader = make_dataloader(data_root, "test", batch_size=batch_size or int(training.get("batch_size", 16)),
                             image_size=image_size, num_workers=0, seed=int(config.get("project", {}).get("seed", 42)),
                             shuffle=False)
    model = _model_from_checkpoint(checkpoint_path)
    y_true: list[int] = []
    y_pred: list[int] = []
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            logits = model(images.to("cpu"))
            y_true.extend(int(x) for x in labels.tolist())
            y_pred.extend(int(x) for x in logits.argmax(dim=1).tolist())
    report, text = _classification_metrics(y_true, y_pred)
    output_json = PROJECT_ROOT / "reports" / "custom_cnn_evaluation.json"
    _atomic_json(output_json, report)
    (PROJECT_ROOT / "reports" / "custom_cnn_classification_report.txt").write_text(text, encoding="utf-8")
    _save_confusion_matrix(report["confusion_matrix"], PROJECT_ROOT / "reports" / "figures" / "custom_cnn_confusion_matrix.png")
    return report


def _save_confusion_matrix(matrix: list[list[int]], output: Path) -> None:
    import matplotlib.pyplot as plt
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Bird", "Drone"], yticklabels=["Bird", "Drone"],
           xlabel="Predicted label", ylabel="True label", title="Custom CNN confusion matrix")
    threshold = max(max(row) for row in matrix) / 2 if matrix else 0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i][j]), ha="center", va="center",
                    color="white" if matrix[i][j] > threshold else "black")
    fig.tight_layout(); fig.savefig(output, dpi=160); plt.close(fig)
