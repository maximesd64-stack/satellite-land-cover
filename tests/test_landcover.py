import base64
import io
from collections import Counter

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import FakeData

from landcover.app import create_app
from landcover.data import CLASSES, RandomRotate90, stratified_split
from landcover.evaluate import (
    confusion_matrix,
    per_class_scores,
    predict_all,
    render_confusion,
    top_confusions,
)
from landcover.gradcam import GradCAM, overlay
from landcover.model import build_model, load_checkpoint, save_checkpoint
from landcover.train import train


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("models") / "model.pt"
    save_checkpoint(build_model(pretrained=False), path, {"test_accuracy": 0.0})
    return path


def fake_loader(n=40, seed=0):
    data = FakeData(n, (3, 64, 64), len(CLASSES), transforms.ToTensor(), random_offset=seed)
    return DataLoader(data, batch_size=8)


def sample_image(color=(40, 120, 60)) -> Image.Image:
    array = np.zeros((64, 64, 3), dtype=np.uint8)
    array[:] = color
    array[20:40, :, :] = (90, 90, 100)  # a "road" across the image
    return Image.fromarray(array)


def test_split_is_stratified_and_disjoint():
    targets = [i % 10 for i in range(1000)]
    train_idx, val_idx, test_idx = stratified_split(targets, val=0.1, test=0.2)
    assert len(set(train_idx) | set(val_idx) | set(test_idx)) == 1000
    assert not set(train_idx) & set(test_idx)
    assert Counter(targets[i] for i in test_idx) == {c: 20 for c in range(10)}
    assert stratified_split(targets) == stratified_split(targets)  # reproducible


def test_rotation_augmentation_keeps_shape():
    image = torch.rand(3, 64, 64)
    assert RandomRotate90()(image).shape == image.shape


def test_model_outputs_one_score_per_class():
    model = build_model(pretrained=False)
    assert model(torch.rand(2, 3, 64, 64)).shape == (2, len(CLASSES))


def test_training_loop_runs_and_keeps_the_best_epoch():
    torch.manual_seed(0)
    model, history = train(build_model(pretrained=False), fake_loader(), fake_loader(16, 1), 2)
    assert len(history.epochs) == 2
    assert history.best_val_accuracy == max(e["val_accuracy"] for e in history.epochs)
    assert history.best_epoch in (1, 2)


def test_metrics_and_confusion_matrix(tmp_path):
    targets = np.array([0, 0, 1, 1, 1, 2])
    predictions = np.array([0, 1, 1, 1, 2, 2])
    matrix = confusion_matrix(targets, predictions, 3)
    assert matrix.tolist() == [[1, 1, 0], [0, 2, 1], [0, 0, 1]]
    scores = per_class_scores(matrix, ["a", "b", "c"])
    assert scores[1]["precision"] == pytest.approx(2 / 3)
    assert scores[1]["recall"] == pytest.approx(2 / 3)
    assert top_confusions(matrix, ["a", "b", "c"])[0][0] == 1
    render_confusion(matrix, ["a", "b", "c"], str(tmp_path / "cm.png"))
    assert Image.open(tmp_path / "cm.png").size[0] > 100


def test_predict_all_returns_aligned_arrays():
    targets, predictions = predict_all(build_model(pretrained=False), fake_loader(16))
    assert targets.shape == predictions.shape == (16,)


def test_gradcam_heatmap():
    torch.manual_seed(0)
    model = build_model(pretrained=False)
    heatmap, class_index = GradCAM(model, model.layer4)(torch.rand(3, 64, 64))
    assert heatmap.shape == (64, 64)
    assert heatmap.min() >= 0.0 and heatmap.max() <= 1.0
    assert 0 <= class_index < len(CLASSES)
    assert overlay(sample_image(), heatmap).size == (64, 64)


def test_checkpoint_roundtrip(checkpoint):
    model, meta = load_checkpoint(checkpoint)
    assert meta["classes"] == list(CLASSES)
    again, _ = load_checkpoint(checkpoint)
    x = torch.rand(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(x), again(x))


def test_web_demo(checkpoint):
    client = TestClient(create_app(checkpoint))
    assert "Grad-CAM" in client.get("/").text

    buffer = io.BytesIO()
    sample_image().save(buffer, format="PNG")
    response = client.post("/api/predict", files={"file": ("tile.png", buffer.getvalue())})
    assert response.status_code == 200
    body = response.json()
    assert len(body["predictions"]) == 3
    probabilities = [p["probability"] for p in body["predictions"]]
    assert probabilities == sorted(probabilities, reverse=True) and sum(probabilities) <= 1.0001
    cam = Image.open(io.BytesIO(base64.b64decode(body["gradcam_png"])))
    assert cam.size == (256, 256)


def test_web_demo_rejects_non_images(checkpoint):
    client = TestClient(create_app(checkpoint))
    response = client.post("/api/predict", files={"file": ("x.png", b"not an image")})
    assert response.status_code == 422
