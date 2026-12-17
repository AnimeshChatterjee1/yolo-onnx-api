import io

from PIL import Image


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_metadata(client):
    body = client.get("/metadata").json()
    assert body["network_input"] == [1, 3, 640, 640]
    assert len(body["classes"]) == 80


def test_predict_finds_bus_and_people(client, bus_jpg):
    r = client.post("/predict", files={"image": ("bus.jpg", bus_jpg, "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    labels = [d["label"] for d in body["detections"]]
    assert "bus" in labels
    assert labels.count("person") >= 3
    assert body["image_size"] == [810, 1080]


def test_boxes_are_inside_the_image(client, bus_jpg):
    body = client.post("/predict", files={"image": ("bus.jpg", bus_jpg, "image/jpeg")}).json()
    w, h = body["image_size"]
    for d in body["detections"]:
        x1, y1, x2, y2 = d["box"]
        assert 0 <= x1 < x2 <= w
        assert 0 <= y1 < y2 <= h


def test_high_conf_threshold_filters(client, bus_jpg):
    files = {"image": ("bus.jpg", bus_jpg, "image/jpeg")}
    low = client.post("/predict?conf=0.25", files=files).json()["detections"]
    high = client.post("/predict?conf=0.8", files=files).json()["detections"]
    assert len(high) < len(low)
    assert all(d["confidence"] >= 0.8 for d in high)


def test_blank_image_has_no_detections(client):
    buf = io.BytesIO()
    Image.new("RGB", (320, 240), (114, 114, 114)).save(buf, format="PNG")
    r = client.post("/predict", files={"image": ("blank.png", buf.getvalue(), "image/png")})
    assert r.status_code == 200
    assert r.json()["detections"] == []


def test_wrong_content_type(client):
    r = client.post("/predict", files={"image": ("notes.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_corrupt_image(client):
    r = client.post("/predict", files={"image": ("broken.jpg", b"not really a jpeg", "image/jpeg")})
    assert r.status_code == 400


def test_missing_file_field(client):
    r = client.post("/predict", files={"file": ("bus.jpg", b"x", "image/jpeg")})
    assert r.status_code == 422


def test_conf_out_of_range(client, bus_jpg):
    r = client.post("/predict?conf=1.5", files={"image": ("bus.jpg", bus_jpg, "image/jpeg")})
    assert r.status_code == 422
