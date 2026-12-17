import numpy as np
from PIL import Image

from app.detector import Letterbox, nms, postprocess, preprocess


def test_preprocess_shape_and_range():
    x, lb = preprocess(Image.new("RGB", (1280, 720), (255, 0, 0)))
    assert x.shape == (1, 3, 640, 640)
    assert x.dtype == np.float32
    assert 0.0 <= x.min() and x.max() <= 1.0
    assert lb.scale == 0.5
    assert lb.pad_x == 0 and lb.pad_y == 140


def test_nms_drops_overlapping_box():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [50, 50, 60, 60]], dtype=np.float32)
    scores = np.array([0.9, 0.8, 0.7], dtype=np.float32)
    assert nms(boxes, scores, 0.5) == [0, 2]


def test_postprocess_maps_back_to_original_coordinates():
    # One fake anchor: a 100x100 box centred in the 640 canvas, class 0 at 0.9.
    out = np.zeros((1, 84, 1), dtype=np.float32)
    out[0, :4, 0] = [320, 320, 100, 100]
    out[0, 4, 0] = 0.9
    lb = Letterbox(scale=0.5, pad_x=0, pad_y=140)  # a 1280x720 image
    dets = postprocess(out, lb, (1280, 720), conf=0.25, iou=0.45)
    assert len(dets) == 1
    assert dets[0]["label"] == "person"
    assert dets[0]["box"] == [540.0, 260.0, 740.0, 460.0]
