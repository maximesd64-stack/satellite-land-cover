"""Test-set evaluation: accuracy, per-class scores and a confusion matrix image."""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch import nn
from torch.utils.data import DataLoader


@torch.no_grad()
def predict_all(model: nn.Module, loader: DataLoader) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    targets, predictions = [], []
    for images, labels in loader:
        predictions.append(model(images).argmax(1).numpy())
        targets.append(labels.numpy())
    return np.concatenate(targets), np.concatenate(predictions)


def confusion_matrix(targets: np.ndarray, predictions: np.ndarray, n: int) -> np.ndarray:
    matrix = np.zeros((n, n), dtype=int)
    np.add.at(matrix, (targets, predictions), 1)
    return matrix


def per_class_scores(matrix: np.ndarray, classes: list[str]) -> list[dict[str, float]]:
    scores = []
    for i, name in enumerate(classes):
        tp = matrix[i, i]
        precision = tp / matrix[:, i].sum() if matrix[:, i].sum() else 0.0
        recall = tp / matrix[i].sum() if matrix[i].sum() else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        scores.append(
            {
                "class": name,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
                "support": int(matrix[i].sum()),
            }
        )
    return scores


def top_confusions(matrix: np.ndarray, classes: list[str], k: int = 5) -> list[tuple]:
    off = [
        (int(matrix[i, j]), classes[i], classes[j])
        for i in range(len(classes))
        for j in range(len(classes))
        if i != j and matrix[i, j]
    ]
    return sorted(off, reverse=True)[:k]


def label_font(size: int = 13) -> ImageFont.ImageFont:
    """A TrueType font with accents (Pillow's built-in one has none)."""
    for name in ("DejaVuSans.ttf", "arial.ttf", "Arial.ttf", "Helvetica.ttc"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render_confusion(matrix: np.ndarray, labels: list[str], path: str) -> None:
    """Row-normalised confusion matrix drawn with Pillow (no plotting library needed).

    Diagonal (correct) cells in blue, errors in red, darker = larger share of the row.
    """
    font = label_font()
    n, cell, left, top = len(labels), 48, 180, 170
    image = Image.new("RGB", (left + n * cell + 10, top + n * cell + 10), "white")
    draw = ImageDraw.Draw(image)
    rates = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    worst_error = max((rates[i, j] for i in range(n) for j in range(n) if i != j), default=1)
    for i in range(n):
        draw.text((8, top + i * cell + cell // 2 - 8), labels[i], fill="black", font=font)
        label = Image.new("RGBA", (top - 10, 18), (255, 255, 255, 0))
        ImageDraw.Draw(label).text((0, 0), labels[i], fill="black", font=font)
        rotated = label.rotate(90, expand=True)
        image.paste(rotated, (left + i * cell + cell // 2 - 9, 5), rotated)
        for j in range(n):
            x, y = left + j * cell, top + i * cell
            if i == j:
                strength = rates[i, j]
                color = (int(255 - 200 * strength), int(255 - 150 * strength), 255)
            else:
                strength = rates[i, j] / worst_error if worst_error else 0
                color = (255, int(255 - 160 * strength), int(255 - 160 * strength))
            draw.rectangle([x, y, x + cell - 1, y + cell - 1], fill=color, outline="#dddddd")
            if matrix[i, j]:
                text_color = "white" if i == j else "black"
                draw.text((x + 6, y + cell // 2 - 8), str(matrix[i, j]), fill=text_color, font=font)
    image.save(path)
