"""Export YOLOv8 to ONNX (FP32) and build a statically quantized INT8 copy.

    python scripts/export.py --weights yolov8n.pt --calib datasets/coco128/images/train2017

Calibration images should look like what the model will see in production. Random
COCO images are fine for a demo; for a CCTV model, calibrate on CCTV frames.

Needs the dev requirements (ultralytics pulls in torch). The API itself does not.
"""
import argparse
import random
import shutil
import sys
from pathlib import Path

import onnx
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.detector import preprocess  # noqa: E402  same preprocessing as the API


class ImageFolderReader(CalibrationDataReader):
    def __init__(self, paths: list[Path], input_name: str, size: int):
        self.inputs = iter({input_name: preprocess(Image.open(p), size)[0]} for p in paths)

    def get_next(self):
        return next(self.inputs, None)


def decode_nodes(model_path: Path) -> list[str]:
    """Nodes of the detection head that decode boxes and scores, after the last convs.

    The final output packs box coordinates (0-640) and class scores (0-1) into one
    tensor. With a single 8-bit scale for both, every score rounds to zero and the
    model detects nothing, so this part stays in FP32.
    """
    graph = onnx.load(str(model_path)).graph
    head = [n.name for n in graph.node if n.name.startswith("/model.22/")]
    return [name for name in head if not name.startswith("/model.22/cv")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--calib", help="folder of images used to calibrate INT8")
    ap.add_argument("--skip-int8", action="store_true", help="only export FP32 (used in CI)")
    ap.add_argument("--num-calib", type=int, default=64)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--out", default="models")
    args = ap.parse_args()

    from ultralytics import YOLO

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    stem = Path(args.weights).stem

    exported = Path(YOLO(args.weights).export(format="onnx", imgsz=args.imgsz, opset=17,
                                              simplify=True, dynamic=False))
    fp32 = out / f"{stem}.onnx"
    shutil.move(exported, fp32)
    print("FP32 model:", fp32)
    if args.skip_int8:
        return
    if not args.calib:
        ap.error("--calib is required unless --skip-int8 is given")

    images = sorted(p for p in Path(args.calib).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    random.Random(0).shuffle(images)
    calib = images[: args.num_calib]
    print(f"Calibrating on {len(calib)} images")

    prepped = out / f"{stem}-prep.onnx"
    quant_pre_process(str(fp32), str(prepped))
    int8 = out / f"{stem}-int8.onnx"
    quantize_static(
        str(prepped), str(int8),
        ImageFolderReader(calib, "images", args.imgsz),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        nodes_to_exclude=decode_nodes(prepped),
    )
    prepped.unlink()
    print("INT8 model:", int8)


if __name__ == "__main__":
    main()
