"""ResNet18 pretrained on ImageNet, with a new 10-class head (transfer learning)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from landcover.data import CLASSES, MEAN, STD


def build_model(num_classes: int = len(CLASSES), pretrained: bool = True) -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def save_checkpoint(model: nn.Module, path: str | Path, metrics: dict[str, Any]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "classes": list(CLASSES),
            "mean": MEAN,
            "std": STD,
            "metrics": metrics,
        },
        path,
    )


def load_checkpoint(path: str | Path) -> tuple[nn.Module, dict[str, Any]]:
    # weights_only=True: never execute code from a checkpoint file.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(len(checkpoint["classes"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
