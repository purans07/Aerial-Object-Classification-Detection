from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from src.yolo_pipeline import (
    atomic_write_json,
    load_yolo_model,
    parse_yolo_annotation,
    prediction_records,
    verify_dataset,
)


ROOT = Path(__file__).resolve().parents[1]


def test_parse_yolo_normalized_annotation(tmp_path):
    label = tmp_path / "sample.txt"
    label.write_text("1 0.5 0.5 0.25 0.4\n")
    assert parse_yolo_annotation(label) == [
        {"class_id": 1, "x_center": 0.5, "y_center": 0.5, "width": 0.25, "height": 0.4}
    ]


@pytest.mark.parametrize("row", ["2 0.5 0.5 0.2 0.2", "0 0.1 0.5 0.5 0.2", "0 0 0 0 0.2", "bad"])
def test_parse_yolo_rejects_invalid_boxes(tmp_path, row):
    label = tmp_path / "bad.txt"
    label.write_text(row + "\n")
    with pytest.raises(ValueError):
        parse_yolo_annotation(label)


def test_parse_empty_label_as_no_rows(tmp_path):
    label = tmp_path / "empty.txt"
    label.write_text("\n")
    assert parse_yolo_annotation(label) == []


def test_dataset_configuration_and_structure():
    report = verify_dataset(ROOT / "object_detection_Dataset", ROOT / "config" / "detection.yaml")
    assert not report["path_errors"]
    assert sum(s["images"] for s in report["splits"].values()) == 3400
    assert sum(s["empty_labels"] for s in report["splits"].values()) == 81


def test_local_pretrained_model_and_checkpoint_loading():
    checkpoint = ROOT / "models" / "yolo" / "weights" / "yolo26n.pt"
    model = load_yolo_model(checkpoint)
    assert model.task == "detect"
    assert model.ckpt_path == str(checkpoint.resolve())
    assert len(model.names) == 80  # Original COCO head; Ultralytics adapts it to the dataset's two classes for training.


def test_prediction_records_keep_class_confidence_and_box():
    result = SimpleNamespace(
        path="image.jpg",
        names={0: "Bird"},
        boxes=SimpleNamespace(
            xyxy=torch.tensor([[1.0, 2.0, 10.0, 20.0]]),
            conf=torch.tensor([0.91]),
            cls=torch.tensor([0.0]),
        ),
    )
    assert prediction_records([result]) == [{
        "image": "image.jpg",
        "detections": [{"class_id": 0, "class_name": "Bird", "confidence": pytest.approx(0.91), "xyxy": [1.0, 2.0, 10.0, 20.0]}],
    }]


def test_evaluation_json_is_written_atomically(tmp_path):
    output = tmp_path / "evaluation.json"
    atomic_write_json(output, {"map50": 0.7, "test_split": True})
    assert output.exists()
    assert not output.with_suffix(".json.tmp").exists()
    assert '"map50": 0.7' in output.read_text()
