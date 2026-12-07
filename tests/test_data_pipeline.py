from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_image_loading_resize_normalization_and_encoding():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.data_preprocessing import ClassificationImageDataset, CLASS_TO_INDEX
    dataset = ClassificationImageDataset(ROOT / "classification_dataset", "valid", image_size=224)
    image, label = dataset[0]
    assert tuple(image.shape) == (3, 224, 224)
    assert image.dtype == torch.float32
    assert 0 <= float(image.min()) <= float(image.max()) <= 1
    assert label in (0, 1)
    assert CLASS_TO_INDEX == {"bird": 0, "drone": 1}


def test_validation_and_testing_are_not_augmented():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.data_preprocessing import ClassificationImageDataset
    for split in ("valid", "test"):
        dataset = ClassificationImageDataset(ROOT / "classification_dataset", split)
        assert dataset.augment is False
        with pytest.raises(ValueError):
            dataset.load_pil(0, augmented=True)


def test_train_augmentation_and_split_counts():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.data_preprocessing import ClassificationImageDataset, load_splits
    train = ClassificationImageDataset(ROOT / "classification_dataset", "train", augment=True)
    assert train.augment is True
    augmented_image, augmented_label = train[0]
    assert tuple(augmented_image.shape) == (3, 224, 224)
    assert augmented_label in (0, 1)
    assert len(train) == 2662
    loaders = load_splits(ROOT / "classification_dataset", batch_size=16, num_workers=0)
    assert {k: len(v.dataset) for k, v in loaders.items()} == {"train": 2662, "valid": 442, "test": 215}
    batch_images, batch_labels = next(iter(loaders["train"]))
    assert tuple(batch_images.shape) == (16, 3, 224, 224)
    assert batch_images.dtype == torch.float32 and batch_labels.shape == (16,)


def test_corrected_yolo_config_and_annotations():
    yaml = pytest.importorskip("yaml")
    from src.dataset_validation import validate_yolo_dataset
    config = ROOT / "config" / "detection.yaml"
    cfg = yaml.safe_load(config.read_text())
    assert Path(cfg["path"]).resolve() == (ROOT / "object_detection_Dataset").resolve() if not Path(cfg["path"]).is_absolute() else Path(cfg["path"]).is_dir()
    report = validate_yolo_dataset(ROOT / "object_detection_Dataset", config)
    assert report["path_errors"] == []
    assert report["invalid_rows"] == []
    assert report["class_names"] == ["Bird", "drone"]
    assert report["class_ids"] == [0, 1]
    expected = {"train": 2728, "valid": 448, "test": 224}
    for split, image_count in expected.items():
        result = report["splits"][split]
        assert result["images"] == image_count
        assert result["labels"] == image_count
        assert result["missing_labels"] == result["missing_images"] == 0
        assert result["corrupt_images"] == result["invalid_label_rows"] == 0


def test_yolo_parser_rejects_bad_boxes(tmp_path):
    pytest.importorskip("yaml")
    from src.dataset_validation import validate_yolo_dataset
    from PIL import Image
    import yaml
    for split in ("train", "valid", "test"):
        (tmp_path / split / "images").mkdir(parents=True)
        (tmp_path / split / "labels").mkdir()
    Image.new("RGB", (10, 10)).save(tmp_path / "train/images/a.jpg")
    (tmp_path / "train/labels/a.txt").write_text("0 1.2 0.5 0.2 0.2\n")
    cfg = tmp_path / "data.yaml"
    cfg.write_text(yaml.safe_dump({"path": str(tmp_path), "train": "train/images", "val": "valid/images", "test": "test/images", "nc": 2, "names": ["Bird", "drone"]}))
    report = validate_yolo_dataset(tmp_path, cfg)
    assert report["splits"]["train"]["invalid_label_rows"] == 1
