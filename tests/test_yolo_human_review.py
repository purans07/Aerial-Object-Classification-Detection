import csv

import pytest

from src.yolo_human_review import (
    corrected_label_path,
    initialize_human_review,
    load_review_csv,
    save_review_decision,
    validate_yolo_boxes,
)


def make_audit(tmp_path, split="train"):
    audit = tmp_path / "audit"
    audit.mkdir()
    with (audit / "empty_annotation_audit.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "image_filename", "label_filename", "dataset_split", "image_path", "label_path",
            "contact_sheet", "contact_sheet_item", "suspected_bird_presence",
            "suspected_drone_presence", "audit_notes",
        ])
        writer.writeheader()
        writer.writerow({
            "image_filename": "sample.jpg", "label_filename": "sample.txt", "dataset_split": split,
            "image_path": f"{split}/images/sample.jpg", "label_path": f"{split}/labels/sample.txt",
            "suspected_drone_presence": "Likely present", "audit_notes": "AI context only",
        })
    return audit


def decision(status, present, object_class):
    return {"review_status": status, "object_present": present, "object_class": object_class, "reviewer_notes": "reviewed"}


def test_initial_queue_is_pending_and_keeps_ai_out_of_human_decisions(tmp_path):
    audit = make_audit(tmp_path)
    _, rows = initialize_human_review(audit)
    assert rows[0]["Human review status"] == "Pending"
    assert rows[0]["Object present"] == "Uncertain"
    assert rows[0]["Object class"] == "Uncertain"
    assert "human_review.csv" in {p.name for p in audit.iterdir()}
    assert "Human review completed: **0/1**" in (audit / "review_progress.md").read_text()


@pytest.mark.parametrize("box", [
    {"class_id": 2, "x_center": .5, "y_center": .5, "width": .2, "height": .2},
    {"class_id": 1, "x_center": 1.1, "y_center": .5, "width": .2, "height": .2},
    {"class_id": 0, "x_center": .5, "y_center": .5, "width": 0, "height": .2},
    {"class_id": 0, "x_center": .05, "y_center": .5, "width": .2, "height": .2},
])
def test_invalid_yolo_box_is_rejected(box):
    with pytest.raises(ValueError):
        validate_yolo_boxes([box])


def test_confirmed_negative_records_decision_without_creating_label_copy(tmp_path):
    audit = make_audit(tmp_path)
    _, rows = initialize_human_review(audit)
    save_review_decision(audit, rows, "sample.jpg", "train", decision("Confirmed negative", "No", "None"), [])
    assert load_review_csv(audit / "human_review.csv")[0]["Human review status"] == "Confirmed negative"
    assert not corrected_label_path(audit, "train", "sample.txt").exists()


@pytest.mark.parametrize("split", ["train", "valid", "test"])
def test_missing_annotation_writes_only_split_specific_copy(tmp_path, split):
    audit = make_audit(tmp_path, split)
    original = tmp_path / "original.txt"
    original.write_text("", encoding="utf-8")
    _, rows = initialize_human_review(audit)
    box = {"class_id": 1, "x_center": .5, "y_center": .5, "width": .2, "height": .3}
    save_review_decision(audit, rows, "sample.jpg", split, decision("Missing annotation", "Yes", "Drone"), [box])
    copy = corrected_label_path(audit, split, "sample.txt")
    assert copy.read_text().startswith("1 ")
    assert original.read_text() == ""
    assert copy.parent.name == split
    assert f"| {split} | 1 | 1 | 1 | 0 |" in (audit / "corrected_label_validation.md").read_text()


def test_uncertain_decision_does_not_create_correction(tmp_path):
    audit = make_audit(tmp_path)
    _, rows = initialize_human_review(audit)
    save_review_decision(audit, rows, "sample.jpg", "train", decision("Uncertain", "Uncertain", "Uncertain"), [])
    assert not corrected_label_path(audit, "train", "sample.txt").exists()


def test_rejects_boxes_that_do_not_match_confirmed_class(tmp_path):
    audit = make_audit(tmp_path)
    _, rows = initialize_human_review(audit)
    box = {"class_id": 0, "x_center": .5, "y_center": .5, "width": .2, "height": .3}
    with pytest.raises(ValueError, match="classes must match"):
        save_review_decision(audit, rows, "sample.jpg", "train", decision("Missing annotation", "Yes", "Drone"), [box])
