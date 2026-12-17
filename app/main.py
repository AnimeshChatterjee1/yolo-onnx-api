"""HTTP API around the ONNX detector.

    MODEL_PATH=models/yolov8n-int8.onnx uvicorn app.main:app --port 8000
"""
from __future__ import annotations

import io
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from app.detector import COCO_NAMES, Detector

MODEL_PATH = os.getenv("MODEL_PATH", "models/yolov8n.onnx")
NUM_THREADS = int(os.getenv("NUM_THREADS", "0")) or None
MAX_UPLOAD_MB = 10
ALLOWED_TYPES = {"image/jpeg", "image/png", "image/webp"}

detector: Detector | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    detector = Detector(MODEL_PATH, threads=NUM_THREADS)
    yield


app = FastAPI(title="YOLOv8 ONNX detection API", version="0.1.0", lifespan=lifespan)


class Detection(BaseModel):
    label: str
    class_id: int
    confidence: float
    box: list[float]  # x1, y1, x2, y2 in pixels of the uploaded image


class PredictResponse(BaseModel):
    model: str
    image_size: list[int]
    inference_ms: float
    detections: list[Detection]


@app.get("/health")
def health():
    if detector is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ok", "model": detector.model_path.name}


@app.get("/metadata")
def metadata():
    return {
        "model": os.path.basename(MODEL_PATH),
        "input": f"JPEG, PNG or WebP upload, max {MAX_UPLOAD_MB} MB, sent as form field 'image'",
        "network_input": [1, 3, detector.input_size, detector.input_size] if detector else None,
        "preprocessing": "RGB, letterbox to square with grey padding, scale to 0-1",
        "classes": COCO_NAMES,
        "defaults": {"conf": 0.25, "iou": 0.45},
    }


# Plain `def` on purpose: inference is CPU-bound, so FastAPI runs it in a worker thread
# instead of blocking the event loop (and /health with it).
@app.post("/predict", response_model=PredictResponse)
def predict(
    image: UploadFile = File(...),
    conf: float = Query(0.25, ge=0.0, le=1.0),
    iou: float = Query(0.45, ge=0.0, le=1.0),
):
    if image.content_type not in ALLOWED_TYPES:
        raise HTTPException(status_code=415, detail=f"unsupported type {image.content_type}")

    data = image.file.read(MAX_UPLOAD_MB * 1024 * 1024 + 1)
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(status_code=413, detail=f"image larger than {MAX_UPLOAD_MB} MB")

    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="could not decode image")

    detections, infer_ms = detector(img, conf=conf, iou=iou)
    return PredictResponse(
        model=detector.model_path.name,
        image_size=list(img.size),
        inference_ms=round(infer_ms, 2),
        detections=detections,
    )
