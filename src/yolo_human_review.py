"""Human review workflow for empty YOLO labels; source dataset remains read-only."""
from __future__ import annotations

import csv
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Iterable

REVIEW_FIELDS = (
    "Image filename", "Label filename", "Dataset split", "Human review status",
    "Object present", "Object class", "Bounding box review status", "Reviewer notes",
    "Image path", "Label path", "Contact sheet", "Contact sheet item",
)
REVIEW_STATUSES = (
    "Pending", "Confirmed negative", "Missing annotation", "Uncertain",
    "Already correctly annotated",
)
OBJECT_PRESENCE = ("Yes", "No", "Uncertain")
OBJECT_CLASSES = ("Bird", "Drone", "Both", "None", "Uncertain")
SPLITS = ("train", "valid", "test")
CLASS_IDS = {"Bird": 0, "Drone": 1}


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        tmp.write(text)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def _atomic_csv(path: Path, rows: list[dict], fieldnames: Iterable[str] = REVIEW_FIELDS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", newline="", dir=path.parent, delete=False) as tmp:
        writer = csv.DictWriter(tmp, fieldnames=list(fieldnames), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
        tmp_path = Path(tmp.name)
    os.replace(tmp_path, path)


def load_review_csv(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def initialize_human_review(audit_dir: str | Path) -> tuple[Path, list[dict]]:
    """Create the separate human-review queue once; retain it on later launches."""
    audit_dir = Path(audit_dir)
    source_csv = audit_dir / "empty_annotation_audit.csv"
    review_csv = audit_dir / "human_review.csv"
    if review_csv.exists():
        rows = load_review_csv(review_csv)
    else:
        with source_csv.open(encoding="utf-8", newline="") as stream:
            source_rows = list(csv.DictReader(stream))
        rows = [{
            "Image filename": row["image_filename"],
            "Label filename": row["label_filename"],
            "Dataset split": row["dataset_split"],
            "Human review status": "Pending",
            "Object present": "Uncertain",
            "Object class": "Uncertain",
            "Bounding box review status": "Not reviewed",
            "Reviewer notes": "",
            "Image path": row.get("image_path", ""),
            "Label path": row.get("label_path", ""),
            "Contact sheet": row.get("contact_sheet", ""),
            "Contact sheet item": row.get("contact_sheet_item", ""),
        } for row in source_rows]
        _atomic_csv(review_csv, rows)
    write_review_reports(audit_dir, rows)
    return review_csv, rows


def validate_yolo_boxes(rows: Iterable[dict]) -> list[dict]:
    """Validate class IDs and normalized YOLO xywh rows, including image bounds."""
    validated = []
    for index, row in enumerate(rows, start=1):
        try:
            raw_class = float(row["class_id"])
            class_id = int(raw_class)
            xc, yc, width, height = (float(row[key]) for key in ("x_center", "y_center", "width", "height"))
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"Box {index}: class ID and coordinates must be numeric") from exc
        if not math.isfinite(raw_class) or raw_class != class_id or class_id not in (0, 1):
            raise ValueError(f"Box {index}: class_id must be 0 (Bird) or 1 (Drone)")
        coords = (xc, yc, width, height)
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in coords):
            raise ValueError(f"Box {index}: all coordinates must be finite and normalized to [0, 1]")
        if width <= 0 or height <= 0:
            raise ValueError(f"Box {index}: width and height must be positive")
        if xc - width / 2 < -1e-8 or yc - height / 2 < -1e-8 or xc + width / 2 > 1 + 1e-8 or yc + height / 2 > 1 + 1e-8:
            raise ValueError(f"Box {index}: box extends outside normalized image bounds")
        validated.append({
            "class_id": class_id, "x_center": xc, "y_center": yc,
            "width": width, "height": height,
        })
    return validated


def parse_yolo_label_text(text: str) -> list[dict]:
    rows = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Line {line_no}: expected five YOLO columns")
        rows.append(dict(zip(("class_id", "x_center", "y_center", "width", "height"), fields)))
    return validate_yolo_boxes(rows)


def serialize_yolo_boxes(rows: Iterable[dict]) -> str:
    boxes = validate_yolo_boxes(rows)
    if not boxes:
        raise ValueError("At least one bounding box is required for a missing annotation")
    return "".join(
        f"{box['class_id']} {box['x_center']:.6f} {box['y_center']:.6f} {box['width']:.6f} {box['height']:.6f}\n"
        for box in boxes
    )


def corrected_label_path(audit_dir: str | Path, split: str, label_filename: str) -> Path:
    if split not in SPLITS:
        raise ValueError(f"Unsupported dataset split: {split}")
    filename = Path(label_filename)
    if filename.name != label_filename or filename.suffix.lower() != ".txt":
        raise ValueError("Label filename must be a plain .txt filename")
    return Path(audit_dir) / "corrected_labels" / split / filename.name


def _class_ids_for_decision(object_class: str) -> set[int]:
    if object_class == "Bird":
        return {0}
    if object_class == "Drone":
        return {1}
    if object_class == "Both":
        return {0, 1}
    return set()


def _decision_errors(decision: dict, boxes: list[dict], audit_dir: Path, row: dict) -> None:
    status = decision.get("review_status")
    present = decision.get("object_present")
    object_class = decision.get("object_class")
    if status not in REVIEW_STATUSES or status == "Pending":
        raise ValueError("Choose a completed human review status")
    if present not in OBJECT_PRESENCE:
        raise ValueError("Choose Yes, No, or Uncertain for object presence")
    if object_class not in OBJECT_CLASSES:
        raise ValueError("Choose Bird, Drone, Both, None, or Uncertain")
    if status == "Confirmed negative":
        if present != "No" or object_class != "None" or boxes:
            raise ValueError("A confirmed negative must be No / None and have no boxes")
    elif status == "Missing annotation":
        if present != "Yes" or object_class not in {"Bird", "Drone", "Both"}:
            raise ValueError("Missing annotation requires object present Yes and a confirmed class")
        expected_ids = _class_ids_for_decision(object_class)
        actual_ids = {box["class_id"] for box in boxes}
        if not boxes or not expected_ids.issubset(actual_ids) or not actual_ids.issubset(expected_ids):
            raise ValueError("Entered box classes must match the human-confirmed object class")
    elif status == "Uncertain":
        if boxes:
            raise ValueError("Do not save boxes for an uncertain decision")
    elif status == "Already correctly annotated":
        if present != "Yes" or object_class not in {"Bird", "Drone", "Both"} or boxes:
            raise ValueError("Already correctly annotated requires a positive class decision and uses its saved copy")
        saved = corrected_label_path(audit_dir, row["Dataset split"], row["Label filename"])
        if not saved.is_file():
            raise ValueError("No separate corrected-label copy exists to approve as already correct")
        existing = parse_yolo_label_text(saved.read_text(encoding="utf-8"))
        expected_ids = _class_ids_for_decision(object_class)
        actual_ids = {box["class_id"] for box in existing}
        if not expected_ids.issubset(actual_ids) or not actual_ids.issubset(expected_ids):
            raise ValueError("Saved corrected-label classes do not match the selected human class")


def save_review_decision(
    audit_dir: str | Path, rows: list[dict], image_filename: str, dataset_split: str,
    decision: dict, box_rows: Iterable[dict],
) -> list[dict]:
    """Persist one human decision and write a split-isolated label copy if approved."""
    audit_dir = Path(audit_dir)
    if dataset_split not in SPLITS:
        raise ValueError(f"Unsupported dataset split: {dataset_split}")
    box_rows = list(box_rows)
    if decision.get("review_status") == "Missing annotation":
        boxes = validate_yolo_boxes(box_rows)
    else:
        boxes = validate_yolo_boxes(box_rows) if box_rows else []
    row = next((r for r in rows if r["Image filename"] == image_filename and r["Dataset split"] == dataset_split), None)
    if row is None:
        raise KeyError(f"No human-review queue item for {dataset_split}/{image_filename}")
    _decision_errors(decision, boxes, audit_dir, row)
    output_label = corrected_label_path(audit_dir, dataset_split, row["Label filename"])
    previous_status = row["Human review status"]
    if decision["review_status"] == "Missing annotation":
        _atomic_text(output_label, serialize_yolo_boxes(boxes))
        bbox_status = "Reviewed and validated; separate copy saved"
    elif decision["review_status"] == "Already correctly annotated":
        bbox_status = "Reviewed; existing separate copy approved"
    elif decision["review_status"] == "Confirmed negative":
        bbox_status = "Not applicable; human confirmed no target"
    else:
        bbox_status = "Unresolved; no boxes saved"
    if previous_status in {"Missing annotation", "Already correctly annotated"} and decision["review_status"] not in {"Missing annotation", "Already correctly annotated"}:
        output_label.unlink(missing_ok=True)
    row["Human review status"] = decision["review_status"]
    row["Object present"] = decision["object_present"]
    row["Object class"] = decision["object_class"]
    row["Bounding box review status"] = bbox_status
    row["Reviewer notes"] = str(decision.get("reviewer_notes", "")).strip()
    _atomic_csv(audit_dir / "human_review.csv", rows)
    write_review_reports(audit_dir, rows)
    return rows


def _validate_correction_tree(audit_dir: Path, rows: list[dict]) -> tuple[dict, list[str]]:
    counts = {split: {"files": 0, "boxes": 0, "valid": 0, "errors": 0} for split in SPLITS}
    errors = []
    by_key = {(row["Dataset split"], row["Label filename"]): row for row in rows}
    base = audit_dir / "corrected_labels"
    seen = set()
    for split in SPLITS:
        split_dir = base / split
        if not split_dir.is_dir():
            continue
        for label in sorted(split_dir.glob("*.txt")):
            counts[split]["files"] += 1
            key = (split, label.name)
            seen.add(key)
            review = by_key.get(key)
            if review is None:
                errors.append(f"{split}/{label.name}: no human-review queue row")
            elif review["Human review status"] not in {"Missing annotation", "Already correctly annotated"}:
                errors.append(f"{split}/{label.name}: review status does not approve a correction")
            try:
                boxes = parse_yolo_label_text(label.read_text(encoding="utf-8"))
                if not boxes:
                    raise ValueError("corrected label is empty")
                counts[split]["boxes"] += len(boxes)
                counts[split]["valid"] += 1
            except (OSError, UnicodeError, ValueError) as exc:
                errors.append(f"{split}/{label.name}: {exc}")
    for row in rows:
        key = (row["Dataset split"], row["Label filename"])
        if row["Human review status"] == "Missing annotation" and key not in seen:
            errors.append(f"{key[0]}/{key[1]}: approved correction copy is missing")
    for error in errors:
        split = error.split("/", 1)[0]
        if split in counts:
            counts[split]["errors"] += 1
    return counts, errors


def write_review_reports(audit_dir: str | Path, rows: list[dict]) -> None:
    audit_dir = Path(audit_dir)
    total = len(rows)
    status_counts = {status: sum(row["Human review status"] == status for row in rows) for status in REVIEW_STATUSES}
    by_split = {split: sum(row["Dataset split"] == split for row in rows) for split in SPLITS}
    reviewed = total - status_counts["Pending"]
    corrections, errors = _validate_correction_tree(audit_dir, rows)
    progress_lines = [
        "# Human YOLO Review Progress", "",
        f"- Queue size: **{total}** images.",
        f"- Human review completed: **{reviewed}/{total}**.",
        f"- Pending: **{status_counts['Pending']}**.", "",
        "| Split | Queue | Reviewed | Pending |", "|---|---:|---:|---:|",
    ]
    for split in SPLITS:
        split_rows = [row for row in rows if row["Dataset split"] == split]
        split_reviewed = sum(row["Human review status"] != "Pending" for row in split_rows)
        progress_lines.append(f"| {split} | {by_split[split]} | {split_reviewed} | {by_split[split]-split_reviewed} |")
    progress_lines.extend(["", "| Decision | Count |", "|---|---:|"])
    for status in REVIEW_STATUSES:
        progress_lines.append(f"| {status} | {status_counts[status]} |")
    progress_lines.extend(["", f"Separate corrected label copies: **{sum(c['files'] for c in corrections.values())}**.", ""])
    _atomic_text(audit_dir / "review_progress.md", "\n".join(progress_lines))

    validation_lines = [
        "# Corrected Label Validation", "",
        "Only human-confirmed corrections saved under `corrected_labels/<split>/` are checked. Original dataset labels are not read for writing or changed.", "",
        "| Split | Corrected files | Boxes | Valid files | Validation errors |", "|---|---:|---:|---:|---:|",
    ]
    for split in SPLITS:
        c = corrections[split]
        validation_lines.append(f"| {split} | {c['files']} | {c['boxes']} | {c['valid']} | {c['errors']} |")
    validation_lines.extend(["", f"Total validation errors: **{len(errors)}**."])
    if errors:
        validation_lines.extend(["", "## Errors", ""] + [f"- {error}" for error in errors])
    elif not sum(c["files"] for c in corrections.values()):
        validation_lines.extend(["", "No human-confirmed corrected labels exist yet, so there are no corrected copies to validate."])
    else:
        validation_lines.extend(["", "All saved corrected-label copies passed YOLO row validation: class ID, finite normalized coordinates, positive dimensions, and image-boundary checks."])
    _atomic_text(audit_dir / "corrected_label_validation.md", "\n".join(validation_lines) + "\n")
