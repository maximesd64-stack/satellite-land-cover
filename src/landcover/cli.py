"""Command line: ``landcover train | predict | serve``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

DEFAULT_MODEL = "models/landcover_resnet18.pt"


def _train(args: argparse.Namespace) -> int:
    import torch

    from landcover.data import CLASSES, LABELS_FR, eurosat_loaders
    from landcover.evaluate import (
        confusion_matrix,
        per_class_scores,
        predict_all,
        render_confusion,
        top_confusions,
    )
    from landcover.model import build_model, save_checkpoint
    from landcover.train import train

    torch.manual_seed(args.seed)
    train_loader, val_loader, test_loader = eurosat_loaders(
        args.data, batch_size=args.batch_size, workers=args.workers, seed=args.seed
    )
    model, history = train(build_model(), train_loader, val_loader, args.epochs, args.lr, args.seed)

    # One evaluation on the held-out test set, with the model chosen on validation.
    targets, predictions = predict_all(model, test_loader)
    matrix = confusion_matrix(targets, predictions, len(CLASSES))
    metrics = {
        "test_accuracy": float((targets == predictions).mean()),
        "test_size": int(len(targets)),
        "best_epoch": history.best_epoch,
        "best_val_accuracy": history.best_val_accuracy,
        "history": history.epochs,
        "per_class": per_class_scores(matrix, list(CLASSES)),
        "top_confusions": top_confusions(matrix, list(CLASSES)),
        "confusion_matrix": matrix.tolist(),
    }
    save_checkpoint(model, args.out, {k: metrics[k] for k in ("test_accuracy", "best_epoch")})
    Path("results").mkdir(exist_ok=True)
    Path("results/metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    Path("docs").mkdir(exist_ok=True)
    render_confusion(matrix, [LABELS_FR[c] for c in CLASSES], "docs/confusion_matrix.png")
    print(f"Test accuracy: {metrics['test_accuracy']:.4f} on {metrics['test_size']} images")
    for count, true, predicted in metrics["top_confusions"]:
        print(f"  {count:3d} × {true} predicted as {predicted}")
    return 0


def _predict(args: argparse.Namespace) -> int:
    from PIL import Image

    from landcover.predict import Predictor

    predictions, explanation = Predictor(args.model).predict(Image.open(args.image))
    for p in predictions:
        print(f"{p.label_fr:<24} {p.probability:6.1%}")
    if args.gradcam:
        explanation.resize((256, 256)).save(args.gradcam)
        print(f"Grad-CAM saved to {args.gradcam}")
    return 0


def _serve(args: argparse.Namespace) -> int:
    import os

    import uvicorn

    os.environ.setdefault("LANDCOVER_MODEL", args.model)
    uvicorn.run("landcover.app:create_app", factory=True, host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(prog="landcover")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="fine-tune on EuroSAT and evaluate on the test split")
    p.add_argument("--data", default="data")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=DEFAULT_MODEL)
    p.set_defaults(func=_train)

    p = sub.add_parser("predict", help="classify one image")
    p.add_argument("image")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--gradcam", help="where to save the Grad-CAM overlay (PNG)")
    p.set_defaults(func=_predict)

    p = sub.add_parser("serve", help="start the web demo")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=_serve)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
