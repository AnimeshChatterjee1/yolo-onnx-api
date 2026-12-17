"""mAP for each model on a labelled dataset, using Ultralytics' validator.

    python scripts/evaluate.py yolov8n.pt models/yolov8n.onnx models/yolov8n-int8.onnx --data coco128.yaml

coco128 is a slice of COCO *train*, so absolute numbers are optimistic. Use it to
compare the models with each other, and coco.yaml (val2017) for numbers you quote.
"""
import argparse

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--data", default="coco128.yaml")
    args = ap.parse_args()

    results = []
    for m in args.models:
        metrics = YOLO(m, task="detect").val(data=args.data, imgsz=640, batch=1, verbose=False, plots=False)
        results.append((m, metrics.box.map50, metrics.box.map))

    print("\n| Model | mAP50 | mAP50-95 |\n|---|---|---|")
    for m, m50, m5095 in results:
        print(f"| {m} | {m50:.3f} | {m5095:.3f} |")


if __name__ == "__main__":
    main()
