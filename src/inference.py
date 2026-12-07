"""CPU inference adapters for the saved classification and detection checkpoints."""
from pathlib import Path
from typing import Any
import io
import torch
from PIL import Image
from torchvision.models import MobileNet_V2_Weights
from src.mobilenet_model import MobileNetV2Classifier, imagenet_transform, load_image, CLASS_NAMES
from src.yolo_pipeline import load_yolo_model, prediction_records
from src.utils import PROJECT_ROOT

MOBILENET_CHECKPOINT = PROJECT_ROOT / 'models/mobilenet_v2/best_model.pth'
YOLO_CHECKPOINT = PROJECT_ROOT / 'models/yolo/phase5_yolo26n_cpu/weights/best.pt'


def load_mobilenet_checkpoint(path: str | Path = MOBILENET_CHECKPOINT):
    path=Path(path)
    if not path.is_file(): raise FileNotFoundError(f'MobileNetV2 checkpoint not found: {path}')
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    model=MobileNetV2Classifier(pretrained=False,weights=None,freeze_features=True).cpu()
    model.load_state_dict(checkpoint.get('model_state_dict',checkpoint.get('state_dict')),strict=True)
    model.eval()
    return model


def predict_classification(image: Image.Image, model) -> dict[str, Any]:
    rgb=load_image(image)
    transform=imagenet_transform(MobileNet_V2_Weights.DEFAULT)
    tensor=transform(rgb).unsqueeze(0)
    with torch.inference_mode(): probs=torch.softmax(model(tensor),dim=1)[0]
    idx=int(probs.argmax())
    return {'predicted_class':CLASS_NAMES[idx], 'confidence':float(probs[idx]),
            'probabilities':{CLASS_NAMES[i]:float(probs[i]) for i in range(len(CLASS_NAMES))}}


def predict_detection(image: Image.Image, model, confidence: float):
    rgb=load_image(image)
    results=model.predict(source=rgb,conf=float(confidence),device='cpu',verbose=False)
    records=prediction_records(results)[0]
    annotated=Image.fromarray(results[0].plot()[:,:,::-1].copy())
    return {'annotated_image':annotated,'detections':records['detections']}


def upload_to_pil(data: bytes) -> Image.Image:
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            return load_image(im)
    except Exception as exc:
        raise ValueError(f'Invalid or unreadable image: {exc}') from exc
