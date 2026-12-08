"""Read-only inventory and contact-sheet tools for empty YOLO annotations."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from PIL import Image, ImageDraw, ImageFont, ImageOps

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
SPLITS = ("train", "valid", "test")
CSV_FIELDS = (
    "image_filename", "label_filename", "dataset_split", "image_width", "image_height",
    "image_exists", "image_readable", "manual_review_status", "suspected_bird_presence",
    "suspected_drone_presence", "audit_notes", "image_path", "label_path",
    "contact_sheet", "contact_sheet_item",
)


def collect_empty_annotations(dataset_root: str | Path) -> list[dict]:
    """Inventory whitespace-empty YOLO labels and inspect paired image readability."""
    root = Path(dataset_root).expanduser().resolve()
    records = []
    for split in SPLITS:
        image_dir = root / split / "images"
        label_dir = root / split / "labels"
        images_by_stem: dict[str, list[Path]] = {}
        if image_dir.is_dir():
            for image_path in image_dir.iterdir():
                if image_path.is_file() and image_path.suffix.lower() in IMAGE_EXTENSIONS:
                    images_by_stem.setdefault(image_path.stem, []).append(image_path)
        if not label_dir.is_dir():
            continue
        for label_path in sorted(label_dir.glob("*.txt")):
            try:
                if label_path.read_text(encoding="utf-8").strip():
                    continue
            except (OSError, UnicodeError):
                continue
            paired = sorted(images_by_stem.get(label_path.stem, []))
            image_path = paired[0] if len(paired) == 1 else None
            width = height = ""
            readable = False
            if image_path is not None:
                try:
                    with Image.open(image_path) as image:
                        image.verify()
                    with Image.open(image_path) as image:
                        width, height = image.size
                    readable = True
                except Exception:
                    readable = False
            records.append({
                "image_filename": image_path.name if image_path else "",
                "label_filename": label_path.name,
                "dataset_split": split,
                "image_width": width,
                "image_height": height,
                "image_exists": len(paired) == 1,
                "image_readable": readable,
                "manual_review_status": "Pending visual review",
                "suspected_bird_presence": "Not assessed",
                "suspected_drone_presence": "Not assessed",
                "audit_notes": (
                    "Image/label stem is ambiguous; manual pairing required."
                    if len(paired) > 1 else
                    "Matching image is missing."
                    if not paired else
                    "Image cannot be decoded."
                    if not readable else
                    "Empty annotation; visual review pending."
                ),
                "image_path": str(image_path.relative_to(root)) if image_path else "",
                "label_path": str(label_path.relative_to(root)),
                "_image_path_abs": str(image_path) if image_path else "",
            })
    return records


def write_audit_csv(records: Iterable[dict], output_path: str | Path) -> Path:
    """Write the requested audit fields without altering source data."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    return path


def build_contact_sheets(
    records: Iterable[dict], output_dir: str | Path, *, columns: int = 4,
    rows_per_sheet: int = 3, tile_size: tuple[int, int] = (320, 250),
) -> list[Path]:
    """Create paginated, split-grouped PNG contact sheets from paired images."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    records = list(records)
    by_split = {split: [] for split in SPLITS}
    for record in records:
        by_split.setdefault(record["dataset_split"], []).append(record)
    per_sheet = columns * rows_per_sheet
    font = ImageFont.load_default()
    paths = []
    for split in SPLITS:
        entries = by_split.get(split, [])
        if not entries:
            continue
        for page, offset in enumerate(range(0, len(entries), per_sheet), start=1):
            batch = entries[offset:offset + per_sheet]
            sheet = Image.new(
                "RGB", (columns * tile_size[0], rows_per_sheet * tile_size[1]),
                color="#e8edf2",
            )
            draw = ImageDraw.Draw(sheet)
            for index, record in enumerate(batch):
                col, row = index % columns, index // columns
                x, y = col * tile_size[0], row * tile_size[1]
                image_box = (x + 5, y + 5, x + tile_size[0] - 5, y + tile_size[1] - 48)
                abs_path = record.get("_image_path_abs", "")
                if abs_path and record.get("image_readable"):
                    try:
                        with Image.open(abs_path) as source:
                            image = ImageOps.exif_transpose(source).convert("RGB")
                            image.thumbnail((image_box[2] - image_box[0], image_box[3] - image_box[1]))
                        px = image_box[0] + (image_box[2] - image_box[0] - image.width) // 2
                        py = image_box[1] + (image_box[3] - image_box[1] - image.height) // 2
                        sheet.paste(image, (px, py))
                    except Exception:
                        draw.text((x + 12, y + 20), "Image could not be opened", fill="#8b1e1e", font=font)
                else:
                    draw.text((x + 12, y + 20), "Image missing or unreadable", fill="#8b1e1e", font=font)
                position = index + 1
                label = record.get("image_filename") or record.get("label_filename", "(unknown)")
                record["contact_sheet"] = f"contact_sheets/{split}_{page:02d}.png"
                record["contact_sheet_item"] = position
                draw.rectangle((x, y + tile_size[1] - 43, x + tile_size[0], y + tile_size[1]), fill="#10243a")
                draw.text((x + 6, y + tile_size[1] - 36), f"#{position:02d} {label[:39]}", fill="white", font=font)
                if len(label) > 39:
                    draw.text((x + 6, y + tile_size[1] - 21), label[39:78], fill="#dbeafe", font=font)
            sheet_path = output / f"{split}_{page:02d}.png"
            sheet.save(sheet_path, format="PNG")
            paths.append(sheet_path)
    return paths
