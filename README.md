# yolo-onnx-api

YOLOv8n object detection served over HTTP with FastAPI and ONNX Runtime, packaged in Docker. Includes an INT8 build that runs about 1.5x faster than PyTorch on CPU for a ~2 point mAP drop.

PyTorch is only needed to export the model. The API image ships ONNX Runtime alone, which keeps it a fraction of the size of a torch-based image.

## Results

Latency, 100 COCO images, 2-vCPU cloud VM (no GPU):

| Model | Runtime | Size (MB) | Model p50 / p95 (ms) | End-to-end p50 / p95 (ms) |
|---|---|---|---|---|
| yolov8n.pt | PyTorch | 6.5 | 59.6 / 63.2 | 63.6 / 67.7 |
| yolov8n.onnx | ORT FP32 | 12.9 | 72.9 / 75.0 | 77.9 / 80.6 |
| yolov8n-int8.onnx | ORT INT8 | 3.7 | 38.4 / 40.1 | 42.6 / 44.5 |

Accuracy on coco128:

| Model | mAP50 | mAP50-95 |
|---|---|---|
| yolov8n.pt | 0.605 | 0.450 |
| yolov8n.onnx | 0.609 | 0.455 |
| yolov8n-int8.onnx | 0.586 | 0.433 |

Docker image size: TODO (`docker images yolo-onnx-api`)

Notes on these numbers:
- The .pt file is smaller than the FP32 ONNX because Ultralytics stores weights in FP16.
- On this machine, FP32 ONNX Runtime was slightly *slower* than PyTorch. The win comes from INT8, not from ONNX by itself.
- coco128 is a slice of COCO train, and the INT8 calibration images come from it too, so treat the mAP as a relative comparison only. Run `scripts/evaluate.py --data coco.yaml` for numbers on val2017.

## Quick start

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt

# export FP32 + INT8 (downloads yolov8n.pt and uses coco128 for calibration)
yolo settings datasets_dir=datasets
python -c "from ultralytics.utils.downloads import download; download('https://ultralytics.com/assets/coco128.zip', dir='datasets')"
python scripts/export.py --weights yolov8n.pt --calib datasets/coco128/images/train2017

pytest -q
```

Run it locally:

```bash
MODEL_PATH=models/yolov8n-int8.onnx uvicorn app.main:app --port 8000
```

Or in Docker:

```bash
docker build -t yolo-onnx-api .                                   # INT8 by default
docker build --build-arg MODEL=yolov8n.onnx -t yolo-onnx-api:fp32 .
docker run --rm -p 8000:8000 yolo-onnx-api
```

Then open http://localhost:8000/docs, or:

```bash
curl -F "image=@tests/data/bus.jpg;type=image/jpeg" "localhost:8000/predict?conf=0.5"
```

```json
{
  "model": "yolov8n-int8.onnx",
  "image_size": [810, 1080],
  "inference_ms": 43.58,
  "detections": [
    {"label": "person", "class_id": 0, "confidence": 0.9001, "box": [221.5, 408.4, 342.9, 855.8]},
    ...
  ]
}
```

## API

| Endpoint | What it does |
|---|---|
| `GET /health` | 200 once the model is loaded, 503 before. Used by the Docker HEALTHCHECK |
| `GET /metadata` | Input format, preprocessing, class names, default thresholds |
| `POST /predict` | Multipart upload in field `image`. Optional `conf` and `iou` query params (0-1) |

Errors: 415 for non-image content types, 413 over 10 MB, 400 if the file can't be decoded, 422 for a missing field or out-of-range thresholds.

## Things worth knowing

**INT8 and the detection head.** The first INT8 export detected nothing at all. YOLOv8's output tensor concatenates box coordinates (0-640) with class scores (0-1), and a single 8-bit scale for that tensor rounds every score to zero. `export.py` keeps the box/score decoding nodes after the last head convolutions in FP32 and quantizes everything else.

**One preprocessing function.** `app/detector.py` does the letterbox resize used by the API, the INT8 calibration and the benchmark. If calibration used different preprocessing from serving, the quantization scales would be tuned for inputs the model never actually sees.

**Sync endpoint.** `/predict` is a plain `def`, so FastAPI runs it in a thread pool. An `async def` running a 40 ms CPU-bound inference would block the event loop, and `/health` with it.

**Output parity.** FP32 ONNX detections match Ultralytics' own ONNX predictions to within about 0.01 confidence. The small difference comes from PIL vs OpenCV resizing.

## Layout

```
app/detector.py      preprocessing, ONNX Runtime session, NMS
app/main.py          FastAPI routes
scripts/export.py    .pt -> ONNX FP32 -> static INT8 (QDQ, per-channel)
scripts/bench.py     latency table
scripts/evaluate.py  mAP table
tests/               API and detector tests (pytest)
```

## License

YOLOv8 weights and Ultralytics are AGPL-3.0, so this repo is too.
