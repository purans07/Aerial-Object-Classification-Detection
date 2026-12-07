from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_model_initialization_and_forward_output():
    torch = pytest.importorskip("torch")
    from src.model import CustomCNN
    model = CustomCNN(channels=(8, 16, 32, 64), block_dropout=0.0, head_dropout=0.0)
    output = model(torch.rand(2, 3, 224, 224))
    assert tuple(output.shape) == (2, 2)
    assert model.channels == (8, 16, 32, 64)
    assert sum(p.numel() for p in model.parameters()) > 0


def test_prediction_checkpoint_round_trip_and_mapping(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from PIL import Image
    from src.model import CustomCNN
    from src.predict import predict_image, _model_from_checkpoint
    from src.data_preprocessing import CLASS_TO_INDEX
    model_config = {"num_classes": 2, "channels": [4, 8, 16, 32], "block_dropout": 0.0, "head_dropout": 0.0}
    model = CustomCNN(**{k: v for k, v in model_config.items() if k != "num_classes"}, num_classes=2)
    path = tmp_path / "tiny_checkpoint.pth"
    torch.save({"model_state_dict": model.state_dict(), "model_config": model_config,
                "class_to_index": CLASS_TO_INDEX}, path)
    restored = _model_from_checkpoint(path)
    assert not restored.training
    image_path = tmp_path / "input.jpg"
    Image.new("RGB", (64, 80), color=(120, 80, 40)).save(image_path)
    result = predict_image(image_path, path)
    assert result["predicted_class"] in {"Bird", "Drone"}
    assert result["predicted_index"] == (0 if result["predicted_class"] == "Bird" else 1)
    assert 0 <= result["confidence_percent"] <= 100
    assert set(result["probabilities_percent"]) == {"Bird", "Drone"}
    assert abs(sum(result["probabilities_percent"].values()) - 100) < 1e-4


def test_prediction_rejects_invalid_image(tmp_path):
    torch = pytest.importorskip("torch")
    from PIL import Image
    from src.model import CustomCNN
    from src.predict import predict_image
    model = CustomCNN(channels=(4, 8, 16, 32), block_dropout=0.0, head_dropout=0.0)
    checkpoint = tmp_path / "model.pth"
    torch.save({"model_state_dict": model.state_dict(),
                "model_config": {"num_classes": 2, "channels": [4, 8, 16, 32], "block_dropout": 0.0, "head_dropout": 0.0}}, checkpoint)
    invalid = tmp_path / "not_an_image.jpg"
    invalid.write_text("not an image")
    with pytest.raises(ValueError, match="Could not load a valid image"):
        predict_image(invalid, checkpoint)
