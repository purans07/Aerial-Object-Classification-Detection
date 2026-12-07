"""Read-only dataset and YOLO annotation validation utilities."""
from __future__ import annotations
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
import math
from typing import Any

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

@dataclass
class SplitValidation:
    split: str
    images: int = 0
    labels: int = 0
    missing_labels: int = 0
    missing_images: int = 0
    corrupt_images: int = 0
    invalid_label_rows: int = 0
    empty_labels: int = 0
    boxes: int = 0


def _read_config(config_path: Path) -> dict[str, Any]:
    """Read the project's simple YAML config; supports PyYAML or a small fallback."""
    raw = config_path.read_text(encoding="utf-8")
    try:
        import yaml
        return yaml.safe_load(raw) or {}
    except ImportError:
        import re
        cfg: dict[str, Any] = {}
        in_names = False
        parsed_names: dict[int, str] = {}
        for line in raw.splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            if line.startswith("names:"):
                in_names = True
                inline = line.partition(":")[2].strip()
                if inline.startswith("["):
                    cfg["names"] = [item.strip().strip("\"' ") for item in inline.strip("[]").split(",") if item.strip()]
                    in_names = False
                continue
            if in_names:
                match = re.match(r"\s*(\d+)\s*:\s*(.+?)\s*$", line)
                if match:
                    parsed_names[int(match.group(1))] = match.group(2).strip().strip("\"'")
                    continue
                if not line[:1].isspace():
                    in_names = False
            match = re.match(r"^([A-Za-z_]+)\s*:\s*(.*?)\s*$", line)
            if match:
                key, value = match.groups()
                if key in {"nc"}:
                    cfg[key] = int(value)
                elif value:
                    cfg[key] = value.strip("\"'")
        if parsed_names:
            cfg["names"] = [parsed_names[k] for k in sorted(parsed_names)]
        return cfg


def validate_yolo_dataset(dataset_root: str | Path, config_path: str | Path | None = None,
                          class_names: list[str] | None = None) -> dict[str, Any]:
    """Validate split paths, image-label basenames, decodability, and YOLO rows.

    Empty label files are counted and accepted as structurally valid negatives; their
    semantic correctness requires visual review and is not inferred here.
    """
    root = Path(dataset_root).expanduser().resolve()
    if class_names is None:
        class_names = ["Bird", "drone"]
    report: dict[str, Any] = {"dataset_root": str(root), "class_names": class_names,
                              "class_ids": list(range(len(class_names))), "splits": {},
                              "invalid_rows": [], "corrupt_images": [], "path_errors": []}
    cfg: dict[str, Any] = {}
    if config_path:
        cfg_path = Path(config_path).expanduser().resolve()
        cfg = _read_config(cfg_path)
        names = cfg.get("names")
        if isinstance(names, dict):
            names = [names[k] for k in sorted(names, key=lambda x: int(x))]
        if names is not None:
            report["class_names"] = names
            class_names = list(names)
        if cfg.get("nc") != len(class_names):
            report["path_errors"].append(f"nc={cfg.get('nc')} but {len(class_names)} class names supplied")
        config_root = Path(cfg.get("path", cfg_path.parent)).expanduser()
        if not config_root.is_absolute():
            config_root_from_yaml = (cfg_path.parent / config_root).resolve()
            config_root = config_root_from_yaml if config_root_from_yaml.is_dir() else config_root.resolve()
        for split, key in (("train", "train"), ("valid", "val"), ("test", "test")):
            raw = cfg.get(key)
            if raw is None:
                report["path_errors"].append(f"Missing {key!r} path in YAML")
                continue
            image_dir = Path(raw).expanduser()
            if not image_dir.is_absolute():
                image_dir = (config_root / image_dir).resolve()
            if not image_dir.is_dir():
                report["path_errors"].append(f"{key} image directory does not exist: {image_dir}")
            else:
                expected = (root / split / "images").resolve()
                if image_dir != expected:
                    report["path_errors"].append(f"{key} resolves to {image_dir}; expected {expected}")
    for split in ("train", "valid", "test"):
        image_dir, label_dir = root / split / "images", root / split / "labels"
        result = SplitValidation(split=split)
        if not image_dir.is_dir() or not label_dir.is_dir():
            report["path_errors"].append(f"Missing split image/label directory for {split}: {image_dir}, {label_dir}")
            report["splits"][split] = asdict(result)
            continue
        images = {p.stem: p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS}
        labels = {p.stem: p for p in label_dir.glob("*.txt") if p.is_file()}
        result.images, result.labels = len(images), len(labels)
        result.missing_labels = len(set(images) - set(labels))
        result.missing_images = len(set(labels) - set(images))
        for stem, path in images.items():
            try:
                with Image.open(path) as image:
                    image.verify()
            except Exception as exc:
                result.corrupt_images += 1
                report["corrupt_images"].append({"path": str(path), "error": str(exc)})
        for stem, path in labels.items():
            lines = path.read_text(encoding="utf-8").splitlines()
            if not any(line.strip() for line in lines):
                result.empty_labels += 1
                continue
            for line_number, line in enumerate(lines, 1):
                values = line.split()
                error = None
                if len(values) != 5:
                    error = f"expected 5 columns, got {len(values)}"
                else:
                    try:
                        class_float = float(values[0])
                        cid = int(class_float)
                        coords = [float(value) for value in values[1:]]
                        if not math.isfinite(class_float) or class_float != cid:
                            error = "class ID must be an integer"
                        elif cid < 0 or cid >= len(class_names):
                            error = f"class ID {cid} outside 0..{len(class_names)-1}"
                        elif any(not math.isfinite(v) or v < 0 or v > 1 for v in coords):
                            error = "coordinates and dimensions must be finite and within [0, 1]"
                        else:
                            xc, yc, width, height = coords
                            if width <= 0 or height <= 0:
                                error = "width and height must be positive"
                            elif xc - width / 2 < -1e-8 or yc - height / 2 < -1e-8 or xc + width / 2 > 1 + 1e-8 or yc + height / 2 > 1 + 1e-8:
                                error = "box extends beyond normalized image bounds"
                    except (ValueError, OverflowError):
                        error = "class ID and coordinates must be numeric"
                if error:
                    result.invalid_label_rows += 1
                    report["invalid_rows"].append({"path": str(path), "line": line_number, "error": error})
                else:
                    result.boxes += 1
        report["splits"][split] = asdict(result)
    return report


def validate_classification_dataset(root: str | Path) -> dict[str, Any]:
    root = Path(root).expanduser().resolve()
    result: dict[str, Any] = {"root": str(root), "splits": {}, "corrupt_images": []}
    for split in ("train", "valid", "test"):
        result["splits"][split] = {}
        for class_name in ("bird", "drone"):
            folder = root / split / class_name
            paths = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            result["splits"][split][class_name] = len(paths)
            for path in paths:
                try:
                    with Image.open(path) as im: im.verify()
                except Exception as exc:
                    result["corrupt_images"].append({"path": str(path), "error": str(exc)})
    return result
