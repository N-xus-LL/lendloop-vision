import json
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from llvision.api import create_app
from llvision.data import CLASSES, load_ids


@pytest.fixture
def mapping(tmp_path, monkeypatch):
    path = tmp_path / "ids.json"
    path.write_text(json.dumps({key: f"fixture-{key}" for key, _ in CLASSES}))
    monkeypatch.setenv("LL_CATEGORY_IDS", str(path))
    monkeypatch.setenv("LL_CHECKPOINT", str(tmp_path / "absent.pt"))
    monkeypatch.setenv("LL_THRESHOLD", "0.5")
    monkeypatch.setenv("LL_MAX_BYTES", "1024")
    monkeypatch.setenv("LL_MAX_PIXELS", "100")
    return path


def encoded(fmt="PNG", size=8):
    out = BytesIO()
    Image.new("RGB", (size, size)).save(out, fmt)
    return out.getvalue()


def upload(client, raw):
    return client.post("/predict", files={"image": ("photo.jpg", raw, "image/jpeg")})


def test_mapping(mapping):
    template = Path(__file__).parents[1] / "category_ids.example.json"
    assert list(json.loads(template.read_text())) == list(dict(CLASSES))
    with pytest.raises(ValueError):
        load_ids(template)
    ids = load_ids(mapping)
    ids["educational"] = ids["tools_diy"]
    mapping.write_text(json.dumps(ids))
    with pytest.raises(ValueError, match="unique"):
        load_ids(mapping)


@pytest.mark.parametrize("score,expected", [(0.49, False), (0.5, True), (0.9, True)])
def test_success(mapping, score, expected):
    with TestClient(create_app(predictor=lambda image: ("tools_diy", score))) as client:
        assert client.get("/health").json() == {"status": "ok"}
        response = upload(client, encoded("JPEG"))
        assert response.status_code == 200
        assert response.json() == {
            "category": "Tools & DIY Equipment", "category_id": "fixture-tools_diy",
            "confidence": score, "suggest": expected,
        }


def test_override(mapping, monkeypatch):
    monkeypatch.setenv("LL_THRESHOLD", "0.8")
    with TestClient(create_app(predictor=lambda image: ("educational", 0.7))) as client:
        assert upload(client, encoded()).json()["suggest"] is False


def test_bad_inputs(mapping):
    with TestClient(create_app(predictor=lambda image: pytest.fail("unexpected call"))) as client:
        assert client.post("/predict").status_code == 422
        assert upload(client, b"").status_code == 400
        assert upload(client, b"corrupt").status_code == 400
        assert upload(client, encoded("GIF")).status_code == 415
        assert upload(client, encoded(size=11)).status_code == 413
        assert upload(client, b"a" * 1025).status_code == 413


def test_unavailable(mapping):
    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 503
        assert upload(client, encoded()).status_code == 503
    mapping.write_text("{}")
    with TestClient(create_app(predictor=lambda image: pytest.fail())) as client:
        assert client.get("/health").status_code == 503
        assert "mapping" in upload(client, encoded()).json()["detail"]


def test_failed_inference(mapping):
    def fail(image):
        raise RuntimeError("internal detail")

    with TestClient(create_app(predictor=fail)) as client:
        response = upload(client, encoded())
        assert response.status_code == 500
        assert response.json() == {"detail": "Inference failed"}
