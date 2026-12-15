"""Web demo: upload a satellite image, get the land cover and a Grad-CAM map.

Run with: ``uvicorn landcover.app:create_app --factory``
"""

from __future__ import annotations

import base64
import io
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image, UnidentifiedImageError

from landcover.predict import Predictor

MAX_BYTES = 5 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 20_000_000  # refuse decompression bombs

PAGE = Path(__file__).with_name("index.html")


def create_app(checkpoint: str | Path | None = None) -> FastAPI:
    checkpoint = checkpoint or os.environ.get("LANDCOVER_MODEL", "models/landcover_resnet18.pt")
    predictor = Predictor(checkpoint)
    app = FastAPI(title="landcover")

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return PAGE.read_text(encoding="utf-8")

    @app.get("/api/model")
    def model_info() -> dict[str, object]:
        return {"classes": predictor.classes, "metrics": predictor.metrics}

    @app.post("/api/predict")
    async def predict(file: UploadFile = File(...)) -> dict[str, object]:  # noqa: B008
        data = await file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, "image larger than 5 MB")
        try:
            image = Image.open(io.BytesIO(data))
            image.load()
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise HTTPException(422, "not a readable image") from exc
        predictions, explanation = predictor.predict(image)
        buffer = io.BytesIO()
        explanation.resize((256, 256), Image.Resampling.NEAREST).save(buffer, format="PNG")
        return {
            "predictions": [p.__dict__ for p in predictions],
            "gradcam_png": base64.b64encode(buffer.getvalue()).decode(),
        }

    return app
