from __future__ import annotations

import io

import pytest
import qrcode
from fastapi.testclient import TestClient
from PIL import Image

from app.config import METRICS_PATH, MODEL_PATH
from app.main import app

needs_model = pytest.mark.skipif(not MODEL_PATH.exists(), reason="Model belum dilatih.")
needs_metrics = pytest.mark.skipif(not METRICS_PATH.exists(), reason="metrics.json belum ada.")


def make_png(color: str = "white") -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (120, 120), color).save(buffer, format="PNG")
    return buffer.getvalue()


def make_qr_png(value: str) -> bytes:
    image = qrcode.make(value)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_health_shape() -> None:
    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] in {"ok", "degraded"}
    assert isinstance(body["model_loaded"], bool)


def test_scan_rejects_wrong_content_type() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/scan",
            files={"file": ("note.txt", b"hello", "text/plain")},
        )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "UNSUPPORTED_MEDIA_TYPE"


def test_scan_rejects_broken_image() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/scan",
            files={"file": ("broken.png", b"not-an-image", "image/png")},
        )
    assert response.status_code == 415
    assert response.json()["error"]["code"] == "INVALID_IMAGE"


def test_scan_reports_missing_qr() -> None:
    with TestClient(app) as client:
        response = client.post(
            "/api/scan",
            files={"file": ("blank.png", make_png(), "image/png")},
        )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "QR_NOT_FOUND"


@needs_model
def test_scan_url_returns_explanation() -> None:
    with TestClient(app) as client:
        response = client.post("/api/scan-url", json={"url": "https://example.com"})
    assert response.status_code == 200
    body = response.json()
    assert body["verdict"] in {"BERBAHAYA", "TIDAK TERINDIKASI"}
    assert 0.0 <= body["probability"] <= 1.0
    assert len(body["features"]) == 15
    assert len(body["explanation"]["contributions"]) == 15
    assert body["explanation"]["method"] == "tree_shap_pred_contribs"


@needs_model
def test_scan_url_rejects_non_web_payload() -> None:
    with TestClient(app) as client:
        response = client.post("/api/scan-url", json={"url": "WIFI:S:Lab;T:WPA;P:secret;;"})
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "NOT_A_WEB_URL"


@needs_model
def test_scan_qr_image_returns_annotation() -> None:
    payload = "https://example.com/berita"
    with TestClient(app) as client:
        response = client.post(
            "/api/scan",
            files={"file": ("qr.png", make_qr_png(payload), "image/png")},
        )
    assert response.status_code == 200
    body = response.json()
    assert body["url"] == payload
    assert body["annotated_image_b64"]
    assert body["image_mime"] == "image/png"
    assert body["qr_count"] >= 1
    assert body["timing_ms"]["decode"] > 0


@needs_metrics
def test_metrics_expose_both_models_and_test_cases() -> None:
    with TestClient(app) as client:
        response = client.get("/api/metrics")
    assert response.status_code == 200
    body = response.json()
    assert "xgboost" in body["models"]
    assert "random_forest" in body["models"]
    assert len(body["test_cases"]) == 8
