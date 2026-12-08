import csv
from pathlib import Path

from PIL import Image

from src.yolo_annotation_audit import build_contact_sheets, collect_empty_annotations, write_audit_csv


def test_collects_only_empty_labels_and_checks_image(tmp_path):
    images = tmp_path / "train" / "images"
    labels = tmp_path / "train" / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    Image.new("RGB", (37, 19), "navy").save(images / "empty.png")
    (labels / "empty.txt").write_text(" \n\t", encoding="utf-8")
    (images / "nonempty.png").write_bytes((images / "empty.png").read_bytes())
    (labels / "nonempty.txt").write_text("1 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    records = collect_empty_annotations(tmp_path)

    assert len(records) == 1
    assert records[0]["dataset_split"] == "train"
    assert records[0]["image_filename"] == "empty.png"
    assert records[0]["image_exists"] is True
    assert records[0]["image_readable"] is True
    assert (records[0]["image_width"], records[0]["image_height"]) == (37, 19)
    assert records[0]["manual_review_status"] == "Pending visual review"


def test_csv_and_contact_sheet_outputs_are_separate_from_dataset(tmp_path):
    images = tmp_path / "test" / "images"
    labels = tmp_path / "test" / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    Image.new("RGB", (24, 16), "gray").save(images / "sample.jpg")
    (labels / "sample.txt").write_text("", encoding="utf-8")
    records = collect_empty_annotations(tmp_path)
    output = tmp_path / "reports" / "annotation_audit"

    csv_path = write_audit_csv(records, output / "audit.csv")
    sheets = build_contact_sheets(records, output / "contact_sheets")

    with csv_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["image_filename"] == "sample.jpg"
    assert rows[0]["suspected_bird_presence"] == "Not assessed"
    assert len(sheets) == 1 and sheets[0].is_file()
    with Image.open(sheets[0]) as sheet:
        assert sheet.format == "PNG"
    assert (tmp_path / "test" / "labels" / "sample.txt").read_text() == ""
