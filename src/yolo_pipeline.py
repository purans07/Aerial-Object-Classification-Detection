"""Small, testable helpers for the project's Ultralytics YOLO workflow."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from src.dataset_validation import validate_yolo_dataset


def parse_yolo_annotation(path: str | Path, num_classes: int = 2) -> list[dict[str, Any]]:
    """Parse a YOLO detection label file and reject malformed boxes."""
    path = Path(path)
    boxes: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        values = line.split()
        if len(values) != 5:
            raise ValueError(f"{path}:{line_no}: expected 5 columns, found {len(values)}")
        try:
            class_value = float(values[0])
            class_id = int(class_value)
            coords = [float(v) for v in values[1:]]
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{path}:{line_no}: values must be numeric") from exc
        if not math.isfinite(class_value) or class_value != class_id or not 0 <= class_id < num_classes:
            raise ValueError(f"{path}:{line_no}: invalid class id {values[0]!r}")
        if any(not math.isfinite(v) or v < 0 or v > 1 for v in coords):
            raise ValueError(f"{path}:{line_no}: coordinates must be finite and within [0, 1]")
        xc, yc, width, height = coords
        if width <= 0 or height <= 0:
            raise ValueError(f"{path}:{line_no}: width and height must be positive")
        if xc - width / 2 < -1e-8 or yc - height / 2 < -1e-8 or xc + width / 2 > 1 + 1e-8 or yc + height / 2 > 1 + 1e-8:
            raise ValueError(f"{path}:{line_no}: box extends beyond image bounds")
        boxes.append({"class_id": class_id, "x_center": xc, "y_center": yc, "width": width, "height": height})
    return boxes


def verify_dataset(dataset_root: str | Path, data_yaml: str | Path) -> dict[str, Any]:
    """Run the project's read-only structural and annotation validator."""
    report = validate_yolo_dataset(dataset_root, data_yaml)
    if report["path_errors"] or report["invalid_rows"] or report["corrupt_images"]:
        raise ValueError("YOLO dataset validation failed; inspect the verification report")
    for split, counts in report["splits"].items():
        if counts["missing_labels"] or counts["missing_images"]:
            raise ValueError(f"YOLO image/label mismatch in {split}")
    return report


def load_yolo_model(checkpoint: str | Path):
    """Load a local Ultralytics checkpoint without attempting implicit downloads."""
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"YOLO checkpoint does not exist: {checkpoint}")
    cache_root = Path(tempfile.gettempdir()) / "aerialvision-cache"
    ultralytics_cache = cache_root / "ultralytics"
    matplotlib_cache = cache_root / "matplotlib"
    ultralytics_cache.mkdir(parents=True, exist_ok=True)
    matplotlib_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ultralytics_cache))
    os.environ.setdefault("MPLCONFIGDIR", str(matplotlib_cache))
    from ultralytics import YOLO
    return YOLO(str(checkpoint))


def prediction_records(results: list[Any]) -> list[dict[str, Any]]:
    """Convert Ultralytics Results objects into JSON-ready image detections."""
    records = []
    for result in results:
        detections = []
        boxes = result.boxes
        if boxes is not None:
            xyxy = boxes.xyxy.detach().cpu().tolist()
            confs = boxes.conf.detach().cpu().tolist()
            classes = boxes.cls.detach().cpu().tolist()
            for coords, confidence, class_value in zip(xyxy, confs, classes):
                class_id = int(class_value)
                detections.append({
                    "class_id": class_id,
                    "class_name": result.names[class_id],
                    "confidence": float(confidence),
                    "xyxy": [float(v) for v in coords],
                })
        records.append({"image": str(result.path), "detections": detections})
    return records


def atomic_write_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)

