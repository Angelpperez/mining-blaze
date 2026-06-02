from __future__ import annotations

import torch
from torch import nn


class TinyCNN(nn.Module):
    def __init__(self, feature_dim: int = 256) -> None:
        super().__init__()
        self.feature_dim = feature_dim
        self.features = nn.Sequential(
            _conv_block(1, 32),
            nn.MaxPool2d(2),
            _conv_block(32, 64),
            nn.MaxPool2d(2),
            _conv_block(64, 128),
            nn.MaxPool2d(2),
            _conv_block(128, feature_dim),
            nn.AdaptiveAvgPool2d((1, 1)),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.features(x).flatten(1)


class SimCLRModel(nn.Module):
    def __init__(self, encoder_name: str, projection_dim: int = 128) -> None:
        super().__init__()
        self.encoder_name = encoder_name
        self.encoder, feature_dim = build_encoder(encoder_name)
        self.projector = nn.Sequential(
            nn.Linear(feature_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, projection_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(self.encode(x))


def build_encoder(name: str) -> tuple[nn.Module, int]:
    normalized = name.lower()
    if normalized == "tinycnn":
        encoder = TinyCNN(feature_dim=256)
        return encoder, encoder.feature_dim
    if normalized == "resnet18":
        return _build_resnet18_grayscale()
    raise ValueError(f"Unknown encoder '{name}'. Use 'resnet18' or 'tinycnn'.")


def _conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


def _build_resnet18_grayscale() -> tuple[nn.Module, int]:
    from torchvision.models import resnet18

    try:
        model = resnet18(weights=None)
    except TypeError:
        model = resnet18(pretrained=False)

    model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    feature_dim = model.fc.in_features
    model.fc = nn.Identity()
    return model, feature_dim
