"""Fine-tuning loop: AdamW, one-cycle learning rate, label smoothing, best-on-validation."""

from __future__ import annotations

import copy
import logging
import time
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.utils.data import DataLoader

log = logging.getLogger(__name__)


@dataclass
class History:
    epochs: list[dict[str, float]] = field(default_factory=list)
    best_val_accuracy: float = 0.0
    best_epoch: int = 0


@torch.no_grad()
def evaluate_accuracy(model: nn.Module, loader: DataLoader) -> float:
    model.eval()
    correct = total = 0
    for images, targets in loader:
        correct += (model(images).argmax(1) == targets).sum().item()
        total += targets.numel()
    return correct / max(total, 1)


def train(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 3,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[nn.Module, History]:
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=epochs * len(train_loader)
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    history = History()
    best_state = copy.deepcopy(model.state_dict())

    for epoch in range(1, epochs + 1):
        model.train()
        started = time.perf_counter()
        loss_sum = correct = seen = 0
        for images, targets in train_loader:
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()
            scheduler.step()
            loss_sum += loss.item() * targets.numel()
            correct += (logits.argmax(1) == targets).sum().item()
            seen += targets.numel()

        val_accuracy = evaluate_accuracy(model, val_loader)
        record = {
            "epoch": epoch,
            "train_loss": loss_sum / seen,
            "train_accuracy": correct / seen,
            "val_accuracy": val_accuracy,
            "seconds": time.perf_counter() - started,
        }
        history.epochs.append(record)
        log.info(
            "epoch %d  loss %.3f  train %.3f  val %.3f  (%.0fs)",
            epoch,
            record["train_loss"],
            record["train_accuracy"],
            val_accuracy,
            record["seconds"],
        )
        if val_accuracy > history.best_val_accuracy:  # keep the best model, not the last
            history.best_val_accuracy, history.best_epoch = val_accuracy, epoch
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, history
