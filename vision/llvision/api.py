import logging
import math
import os
from contextlib import asynccontextmanager
from io import BytesIO
from pathlib import Path
from threading import Lock

from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image

from .data import CLASSES, load_ids
from .model import Predictor


def decode(raw: bytes, max_pixels: int) -> Image.Image:
    if not raw:
        raise HTTPException(400, "Empty image")
    try:
        with Image.open(BytesIO(raw)) as image:
            if image.format not in {"JPEG", "PNG"}:
                raise HTTPException(415, "Expected JPEG or PNG")
            if image.width * image.height > max_pixels:
                raise HTTPException(413, "Too many pixels")
            image.verify()
        with Image.open(BytesIO(raw)) as image:
            image.load()
            return image.copy()
    except Image.DecompressionBombError as exc:
        raise HTTPException(413, "Too many pixels") from exc
    except (OSError, ValueError, SyntaxError, EOFError) as exc:
        raise HTTPException(400, "Invalid or corrupt image") from exc


def create_app(*, predictor=None) -> FastAPI:
    threshold = float(os.getenv("LL_THRESHOLD", "0.5"))
    max_bytes = int(os.getenv("LL_MAX_BYTES", "10485760"))
    max_pixels = int(os.getenv("LL_MAX_PIXELS", "20000000"))
    if not 0 <= threshold <= 1 or min(max_bytes, max_pixels) <= 0:
        raise ValueError("Check LL_THRESHOLD (0 to 1) and positive upload limits")
    lock = Lock()
    names = dict(CLASSES)

    @asynccontextmanager
    async def lifespan(app):
        app.state.error = "Category ID mapping missing or invalid"
        try:
            app.state.ids = load_ids(Path(os.getenv("LL_CATEGORY_IDS", "category_ids.json")))
            app.state.error = "Model checkpoint missing or invalid"
            app.state.predict = predictor if predictor is not None else Predictor(
                Path(os.getenv("LL_CHECKPOINT", "artifacts/baseline.pt"))
            )
            app.state.error = None
        except Exception:
            logging.exception(app.state.error)
        yield

    app = FastAPI(title="LL-Vision", lifespan=lifespan)

    @app.get("/health")
    async def health():
        if app.state.error:
            raise HTTPException(503, app.state.error)
        return {"status": "ok"}

    @app.post("/predict")
    def predict(image: UploadFile):
        if app.state.error:
            raise HTTPException(503, app.state.error)
        if image.size is not None and image.size > max_bytes:
            raise HTTPException(413, "Image too large")
        if not lock.acquire(blocking=False):
            raise HTTPException(503, "Predictor busy")
        try:
            raw = image.file.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise HTTPException(413, "Image too large")
            decoded = decode(raw, max_pixels)
            try:
                key, confidence = app.state.predict(decoded)
                if key not in names or not math.isfinite(confidence) or not 0 <= confidence <= 1:
                    raise ValueError("Invalid prediction")
            except Exception as exc:
                logging.exception("Inference failed")
                raise HTTPException(500, "Inference failed") from exc
            return {
                "category": names[key],
                "category_id": app.state.ids[key],
                "confidence": confidence,
                "suggest": confidence >= threshold,
            }
        finally:
            lock.release()

    return app


app = create_app()
