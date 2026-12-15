"""Inference on a single image, with an explanation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image

from landcover.data import LABELS_FR, eval_transform
from landcover.gradcam import GradCAM, overlay
from landcover.model import load_checkpoint


@dataclass(frozen=True)
class Prediction:
    label: str
    label_fr: str
    probability: float


class Predictor:
    def __init__(self, checkpoint: str | Path) -> None:
        self.model, meta = load_checkpoint(checkpoint)
        self.classes: list[str] = meta["classes"]
        self.metrics = meta.get("metrics", {})
        self.transform = eval_transform()
        self.cam = GradCAM(self.model, self.model.layer4)

    def predict(self, image: Image.Image, top_k: int = 3) -> tuple[list[Prediction], Image.Image]:
        image = image.convert("RGB")
        tensor = self.transform(image)
        with torch.no_grad():
            probabilities = torch.softmax(self.model(tensor.unsqueeze(0)), dim=1)[0]
        values, indices = probabilities.topk(min(top_k, len(self.classes)))
        predictions = [
            Prediction(self.classes[i], LABELS_FR.get(self.classes[i], self.classes[i]), float(p))
            for p, i in zip(values.tolist(), indices.tolist(), strict=True)
        ]
        heatmap, _ = self.cam(tensor, int(indices[0]))
        return predictions, overlay(image, heatmap)
