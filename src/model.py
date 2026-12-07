"""Compact configurable convolutional network for Bird/Drone classification."""
from __future__ import annotations
from collections.abc import Sequence

import torch
from torch import nn


class ConvBlock(nn.Module):
    """Conv -> batch normalization -> ReLU -> max pooling -> dropout."""
    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class CustomCNN(nn.Module):
    """Four-stage CNN with adaptive pooling and a two-class logit head."""
    def __init__(self, num_classes: int = 2, channels: Sequence[int] = (32, 64, 128, 256),
                 block_dropout: float = 0.1, head_dropout: float = 0.35):
        super().__init__()
        if len(channels) != 4 or any(int(c) < 1 for c in channels):
            raise ValueError("channels must contain four positive filter counts")
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if not 0 <= block_dropout < 1 or not 0 <= head_dropout < 1:
            raise ValueError("dropout probabilities must be in [0, 1)")
        blocks = []
        in_channels = 3
        for out_channels in channels:
            blocks.append(ConvBlock(in_channels, int(out_channels), block_dropout))
            in_channels = int(out_channels)
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=head_dropout) if head_dropout > 0 else nn.Identity(),
            nn.Linear(int(channels[-1]), num_classes),
        )
        self.num_classes = int(num_classes)
        self.channels = tuple(int(c) for c in channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(f"Expected a BCHW RGB tensor, received shape {tuple(x.shape)}")
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
