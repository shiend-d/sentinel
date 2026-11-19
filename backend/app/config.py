from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT / "backend"
MODEL_DIR = BACKEND_DIR / "models"
ASSET_DIR = BACKEND_DIR / "assets"

MODEL_PATH = MODEL_DIR / "sentinelqr_model.ubj"
MODEL_META_PATH = MODEL_DIR / "model_meta.json"
RANDOM_FOREST_PATH = MODEL_DIR / "random_forest_model.joblib"
METRICS_PATH = ASSET_DIR / "metrics.json"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
ALLOWED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/jpg", "image/webp"}
ALLOWED_IMAGE_FORMATS = {"PNG", "JPEG", "WEBP"}

_cors = os.environ.get(
    "SENTINELQR_CORS_ORIGINS",
    "http://localhost:3000,http://127.0.0.1:3000",
)
CORS_ORIGINS = [origin.strip() for origin in _cors.split(",") if origin.strip()]
CORS_ORIGIN_REGEX = r"http://(localhost|127\.0\.0\.1)(:\d+)?"


def require_ready(path: Path, label: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{label} belum ada: {path}")
    return path
