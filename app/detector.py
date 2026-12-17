"""YOLOv8 inference with ONNX Runtime: preprocessing, the forward pass and NMS.

Kept free of FastAPI so the export and benchmark scripts can reuse the exact
same preprocessing the API uses.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

# COCO class names, in the order YOLOv8 was trained on.
COCO_NAMES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]


@dataclass
class Letterbox:
    scale: float
    pad_x: int
    pad_y: int


def preprocess(image: Image.Image, size: int = 640) -> tuple[np.ndarray, Letterbox]:
    """Resize keeping aspect ratio, pad to a square, return NCHW float32 in [0, 1]."""
    image = image.convert("RGB")
    w, h = image.size
    scale = min(size / w, size / h)
    new_w, new_h = round(w * scale), round(h * scale)
    resized = image.resize((new_w, new_h), Image.BILINEAR)

    # 114 grey is the padding colour YOLOv8 was trained with.
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    pad_x = int(round((size - new_w) / 2 - 0.1))
    pad_y = int(round((size - new_h) / 2 - 0.1))
    canvas.paste(resized, (pad_x, pad_y))

    x = np.asarray(canvas, dtype=np.float32) / 255.0
    x = x.transpose(2, 0, 1)[None]  # HWC -> 1xCxHxW
    return np.ascontiguousarray(x), Letterbox(scale, pad_x, pad_y)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    """Plain greedy non-maximum suppression. boxes are xyxy."""
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= iou_threshold]
    return keep


def postprocess(output: np.ndarray, lb: Letterbox, orig_size: tuple[int, int],
                conf: float, iou: float, max_det: int = 300) -> list[dict]:
    # YOLOv8 output is (1, 4 + num_classes, num_anchors): cx, cy, w, h, then class scores.
    pred = output[0].T
    class_scores = pred[:, 4:]
    class_ids = class_scores.argmax(axis=1)
    scores = class_scores[np.arange(len(pred)), class_ids]

    mask = scores >= conf
    if not mask.any():
        return []
    pred, class_ids, scores = pred[mask], class_ids[mask], scores[mask]

    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)

    # Class-aware NMS: shift each class far apart so boxes of different classes never overlap.
    offset = class_ids[:, None] * 7680.0
    keep = nms(boxes + offset, scores, iou)[:max_det]
    boxes, scores, class_ids = boxes[keep], scores[keep], class_ids[keep]

    # Undo the letterbox to get coordinates in the original image.
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] - lb.pad_x) / lb.scale
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] - lb.pad_y) / lb.scale
    orig_w, orig_h = orig_size
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, orig_w)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, orig_h)

    return [
        {
            "label": COCO_NAMES[int(c)],
            "class_id": int(c),
            "confidence": round(float(s), 4),
            "box": [round(float(v), 1) for v in b],
        }
        for b, s, c in zip(boxes, scores, class_ids)
    ]


class Detector:
    def __init__(self, model_path: str | Path, threads: int | None = None):
        self.model_path = Path(model_path)
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(self.model_path), opts,
                                            providers=["CPUExecutionProvider"])
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_size = int(inp.shape[2])

    def __call__(self, image: Image.Image, conf: float = 0.25, iou: float = 0.45) -> tuple[list[dict], float]:
        x, lb = preprocess(image, self.input_size)
        start = time.perf_counter()
        output = self.session.run(None, {self.input_name: x})[0]
        infer_ms = (time.perf_counter() - start) * 1000
        return postprocess(output, lb, image.size, conf, iou), infer_ms
