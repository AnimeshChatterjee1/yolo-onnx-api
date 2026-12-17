"""Latency benchmark for one or more models on a folder of images.

    python scripts/bench.py models/yolov8n.onnx models/yolov8n-int8.onnx --images datasets/coco128/images/train2017
    python scripts/bench.py ... --torch yolov8n.pt     # also time the original PyTorch model

Prints a markdown table you can paste into the README. Run it on the machine you
actually deploy to; numbers from a laptop say little about a Jetson or a Pi.
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.detector import Detector, postprocess, preprocess  # noqa: E402


def percentiles(ms: list[float]) -> str:
    return f"{np.percentile(ms, 50):.1f} / {np.percentile(ms, 95):.1f}"


def bench_onnx(path: str, images: list[Image.Image], warmup: int, threads: int | None):
    det = Detector(path, threads=threads)
    for img in images[:warmup]:
        det(img)
    model_ms, total_ms = [], []
    for img in images:
        t0 = time.perf_counter()
        _, infer = det(img)
        total_ms.append((time.perf_counter() - t0) * 1000)
        model_ms.append(infer)
    return model_ms, total_ms


def bench_torch(path: str, images: list[Image.Image], warmup: int, threads: int | None):
    import torch
    from ultralytics import YOLO

    if threads:
        torch.set_num_threads(threads)
    model = YOLO(path).model.eval()
    model_ms, total_ms = [], []
    with torch.inference_mode():
        for i, img in enumerate(images[:warmup] + images):
            t0 = time.perf_counter()
            x, lb = preprocess(img)
            t1 = time.perf_counter()
            out = model(torch.from_numpy(x))[0].numpy()
            t2 = time.perf_counter()
            postprocess(out, lb, img.size, 0.25, 0.45)
            if i >= warmup:
                model_ms.append((t2 - t1) * 1000)
                total_ms.append((time.perf_counter() - t0) * 1000)
    return model_ms, total_ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="*", help="ONNX model files")
    ap.add_argument("--torch", help="optional .pt file to compare against")
    ap.add_argument("--images", required=True)
    ap.add_argument("-n", type=int, default=100, help="number of images")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--threads", type=int, default=None, help="CPU threads (default: all)")
    args = ap.parse_args()

    paths = sorted(p for p in Path(args.images).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    images = [Image.open(p).convert("RGB") for p in paths[: args.n]]

    rows = []
    if args.torch:
        rows.append((Path(args.torch).name, "PyTorch", os.path.getsize(args.torch),
                     *bench_torch(args.torch, images, args.warmup, args.threads)))
    for m in args.models:
        runtime = "ORT INT8" if "int8" in Path(m).name else "ORT FP32"
        rows.append((Path(m).name, runtime, os.path.getsize(m),
                     *bench_onnx(m, images, args.warmup, args.threads)))

    print(f"\n{len(images)} images, {args.threads or os.cpu_count()} threads\n")
    print("| Model | Runtime | Size (MB) | Model p50 / p95 (ms) | End-to-end p50 / p95 (ms) |")
    print("|---|---|---|---|---|")
    for name, runtime, size, model_ms, total_ms in rows:
        print(f"| {name} | {runtime} | {size / 1e6:.1f} | {percentiles(model_ms)} | {percentiles(total_ms)} |")


if __name__ == "__main__":
    main()
