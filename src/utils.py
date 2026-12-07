"""Shared project paths, split names, image helpers, and deterministic setup."""
from __future__ import annotations
import random
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASSIFICATION_ROOT = PROJECT_ROOT / "classification_dataset"
DETECTION_ROOT = PROJECT_ROOT / "object_detection_Dataset"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
SPLITS = ("train", "valid", "test")
CLASS_NAMES = ("bird", "drone")


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    try:
        import numpy as np
        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def load_rgb(path: str | Path):
    """Return an EXIF-corrected RGB PIL image. Caller owns the returned image."""
    from PIL import Image, ImageOps
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Read YAML using PyYAML; fail with a clear dependency message if absent."""
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to read YAML config files") from exc
    with Path(path).open(encoding="utf-8") as stream:
        return yaml.safe_load(stream)
