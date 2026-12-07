"""Reusable RGB image loading and classification preprocessing pipeline."""
from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import torch
from PIL import Image, ImageEnhance, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

CLASS_TO_INDEX = {"bird": 0, "drone": 1}
INDEX_TO_CLASS = {value: key for key, value in CLASS_TO_INDEX.items()}
SPLIT_ALIASES = {"validation": "valid", "val": "valid", "valid": "valid", "training": "train", "train": "train", "testing": "test", "test": "test"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def seed_everything(seed: int = 42) -> None:
    """Seed Python and PyTorch RNGs for reproducible sampling/augmentation."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ClassificationImageDataset(Dataset):
    """ImageFolder-style dataset returning normalized CHW float tensors and labels."""

    def __init__(self, root: str | Path, split: str = "train", image_size: int = 224,
                 augment: Optional[bool] = None, seed: int = 42):
        self.root = Path(root).expanduser().resolve()
        normalized_split = SPLIT_ALIASES.get(split.lower())
        if normalized_split is None:
            raise ValueError(f"Unsupported split {split!r}; expected train, valid/validation, or test")
        self.split = normalized_split
        self.split_dir = self.root / self.split
        if not self.split_dir.is_dir():
            raise FileNotFoundError(f"Split directory not found: {self.split_dir}")
        self.image_size = int(image_size)
        if self.image_size < 1:
            raise ValueError("image_size must be positive")
        self.augment = self.split == "train" if augment is None else bool(augment)
        if self.augment and self.split != "train":
            raise ValueError("Augmentation is restricted to the training split")
        self.seed = int(seed)
        self.samples: list[tuple[Path, int]] = []
        for class_name, label in CLASS_TO_INDEX.items():
            class_dir = self.split_dir / class_name
            if not class_dir.is_dir():
                raise FileNotFoundError(f"Expected class folder not found: {class_dir}")
            self.samples.extend((p, label) for p in sorted(class_dir.iterdir())
                               if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not self.samples:
            raise ValueError(f"No supported images found under {self.split_dir}")
        self.samples.sort(key=lambda item: str(item[0]))
        self._base_transform = transforms.Compose([
            transforms.Resize((self.image_size, self.image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.0, 0.0, 0.0), std=(1.0, 1.0, 1.0)),
        ])
        self._augmentation = transforms.Compose([
            transforms.RandomRotation(degrees=12),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.18),
        ])

    def __len__(self) -> int:
        return len(self.samples)

    def load_pil(self, index: int, augmented: bool = False) -> Image.Image:
        """Load one RGB image; optional transform uses the caller's seeded PyTorch RNG."""
        path, _ = self.samples[index]
        with Image.open(path) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        if augmented:
            if self.split != "train":
                raise ValueError("Validation and test images cannot be augmented")
            image = self._augmentation(image)
        return image

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        with Image.open(path) as im:
            image = ImageOps.exif_transpose(im).convert("RGB")
        if self.augment:
            # make_dataloader seeds PyTorch before iteration; DataLoader also seeds
            # worker RNGs from its generator when num_workers is greater than zero.
            image = self._augmentation(image)
        image = image.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
        tensor = self._base_transform(image)
        return tensor, label


def make_dataloader(dataset_root: str | Path, split: str, batch_size: int = 32,
                    image_size: int = 224, shuffle: Optional[bool] = None,
                    num_workers: int = 0, seed: int = 42, pin_memory: bool = False) -> DataLoader:
    """Build a CPU-safe DataLoader. Train shuffles by default; evaluation does not."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative")
    dataset = ClassificationImageDataset(dataset_root, split, image_size=image_size, seed=seed)
    if shuffle is None:
        shuffle = dataset.split == "train"
    generator = torch.Generator().manual_seed(seed)
    # With num_workers=0, torchvision transforms consume the main process RNG.
    # For workers>0, DataLoader derives each worker seed from this generator.
    torch.manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=pin_memory, generator=generator, persistent_workers=num_workers > 0)


def load_splits(dataset_root: str | Path, batch_size: int = 32, image_size: int = 224,
                num_workers: int = 0, seed: int = 42) -> dict[str, DataLoader]:
    """Load existing train/valid/test splits without re-splitting or leakage."""
    return {split: make_dataloader(dataset_root, split, batch_size, image_size,
                                   num_workers=num_workers, seed=seed)
            for split in ("train", "valid", "test")}
