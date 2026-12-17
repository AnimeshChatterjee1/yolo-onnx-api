import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MODEL_PATH", str(ROOT / "models" / "yolov8n.onnx"))


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    from app.main import app

    with TestClient(app) as c:  # the context manager runs the startup that loads the model
        yield c


@pytest.fixture(scope="session")
def bus_jpg():
    return (ROOT / "tests" / "data" / "bus.jpg").read_bytes()
