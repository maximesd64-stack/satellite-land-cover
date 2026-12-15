"""Grad-CAM: which part of the image drove the prediction.

The gradients of the predicted class score with respect to the last convolutional
feature maps say how much each map matters; the weighted sum of the maps, kept
positive and upsampled, is a heatmap over the image.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn


class GradCAM:
    def __init__(self, model: nn.Module, layer: nn.Module) -> None:
        self.model = model
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        layer.register_forward_hook(self._capture)

    def _capture(self, module, inputs, output) -> None:
        self._activations = output.detach()
        if output.requires_grad:  # a tensor hook: catches the gradient flowing back
            output.register_hook(self._save_gradient)

    def _save_gradient(self, grad: torch.Tensor) -> None:
        self._gradients = grad.detach()

    def __call__(
        self, image: torch.Tensor, class_index: int | None = None
    ) -> tuple[np.ndarray, int]:
        """``image``: one normalised tensor (3, H, W). Returns a heatmap in [0, 1] and the class."""
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(image.unsqueeze(0))
        if class_index is None:
            class_index = int(logits.argmax(1))
        logits[0, class_index].backward()
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # importance of each map
        cam = F.relu((weights * self._activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[1:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam.numpy(), class_index


def overlay(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    """Blend a heatmap (blue = ignored, red = important) over the image."""
    image = image.convert("RGB").resize(heatmap.shape[::-1])
    h = np.clip(heatmap, 0, 1)
    colors = np.stack([h, 1 - np.abs(h - 0.5) * 2, 1 - h], axis=-1) * 255
    blended = (1 - alpha) * np.asarray(image, dtype=float) + alpha * colors
    return Image.fromarray(blended.clip(0, 255).astype(np.uint8))
