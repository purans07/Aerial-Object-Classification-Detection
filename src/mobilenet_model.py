"""MobileNetV2 transfer-learning model and ImageNet-compatible preprocessing."""
from __future__ import annotations
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2
from torchvision import transforms
from PIL import Image, ImageOps

CLASS_TO_INDEX = {"bird": 0, "drone": 1}
CLASS_NAMES = ("Bird", "Drone")


def imagenet_transform(weights: MobileNet_V2_Weights | None = None):
    """Evaluation transform based on the selected pretrained weights metadata."""
    weights = weights or MobileNet_V2_Weights.DEFAULT
    spec = weights.transforms()
    return transforms.Compose([
        transforms.Resize(spec.resize_size, interpolation=spec.interpolation),
        transforms.CenterCrop(spec.crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=spec.mean, std=spec.std),
    ])


class MobileNetV2Classifier(nn.Module):
    def __init__(self, pretrained: bool = True, weights: MobileNet_V2_Weights | None = None,
                 freeze_features: bool = True, dropout: float = 0.2):
        super().__init__()
        self.pretrained_requested = bool(pretrained)
        self.weights_enum = weights or (MobileNet_V2_Weights.DEFAULT if pretrained else None)
        try:
            self.network = mobilenet_v2(weights=self.weights_enum)
        except Exception as exc:
            if pretrained:
                raise RuntimeError(f"Could not load requested ImageNet MobileNetV2 weights: {exc}") from exc
            raise
        in_features = self.network.classifier[-1].in_features
        self.network.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, 2))
        if freeze_features:
            self.freeze_features()
        self.pretrained_used = self.weights_enum is not None

    def freeze_features(self) -> None:
        for parameter in self.network.features.parameters():
            parameter.requires_grad = False
        for parameter in self.network.classifier.parameters():
            parameter.requires_grad = True

    def unfreeze_last_blocks(self, count: int = 2) -> None:
        if count < 1:
            raise ValueError("count must be at least one")
        for parameter in self.network.features.parameters():
            parameter.requires_grad = False
        for block in list(self.network.features.children())[-count:]:
            for parameter in block.parameters():
                parameter.requires_grad = True
        for parameter in self.network.classifier.parameters():
            parameter.requires_grad = True

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)


def load_image(image: str | Path | Image.Image) -> Image.Image:
    try:
        if isinstance(image, Image.Image):
            return ImageOps.exif_transpose(image).convert("RGB")
        with Image.open(Path(image).expanduser()) as opened:
            return ImageOps.exif_transpose(opened).convert("RGB")
    except (OSError, ValueError, TypeError) as exc:
        raise ValueError(f"Could not load a valid image from {image!r}: {exc}") from exc


def build_train_transform(weights: MobileNet_V2_Weights | None = None):
    weights = weights or MobileNet_V2_Weights.DEFAULT
    spec = weights.transforms()
    return transforms.Compose([
        transforms.RandomRotation(10),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=0, translate=(0.06, 0.06), scale=(0.92, 1.08)),
        transforms.ColorJitter(brightness=0.12),
        transforms.Resize(spec.resize_size, interpolation=spec.interpolation),
        transforms.CenterCrop(spec.crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=spec.mean, std=spec.std),
    ])


def make_mobilenet_loader(root, split, batch_size=8, seed=42, weights=None):
    from torch.utils.data import DataLoader
    from src.data_preprocessing import ClassificationImageDataset
    weights = weights or MobileNet_V2_Weights.DEFAULT
    base = ClassificationImageDataset(root, split, image_size=224, augment=False, seed=seed)
    class Wrapped(torch.utils.data.Dataset):
        def __len__(self): return len(base)
        def __getitem__(self, index):
            path, label = base.samples[index]
            image = load_image(path)
            if split == "train": image = build_train_transform(weights)(image)
            else: image = imagenet_transform(weights)(image)
            return image, label
    generator=torch.Generator().manual_seed(seed)
    return DataLoader(Wrapped(),batch_size=batch_size,shuffle=split=="train",num_workers=0,generator=generator)

def predict_mobilenet(image, checkpoint_path, weights=None):
    weights=weights or MobileNet_V2_Weights.DEFAULT
    checkpoint=torch.load(checkpoint_path,map_location='cpu')
    pretrained=bool(checkpoint.get('pretrained',False))
    model=MobileNetV2Classifier(pretrained=pretrained,weights=weights if pretrained else None,freeze_features=True).cpu()
    model.load_state_dict(checkpoint['state_dict']);model.eval()
    x=imagenet_transform(weights)(load_image(image)).unsqueeze(0)
    with torch.inference_mode(): p=torch.softmax(model(x),1)[0]
    i=int(p.argmax());return {'predicted_class':CLASS_NAMES[i],'confidence_percent':float(p[i])*100,'probabilities_percent':{CLASS_NAMES[j]:float(p[j])*100 for j in range(2)}}
