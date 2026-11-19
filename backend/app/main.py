from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from app.config import (
    ALLOWED_CONTENT_TYPES,
    CORS_ORIGIN_REGEX,
    CORS_ORIGINS,
    MAX_UPLOAD_BYTES,
)
from app.errors import SentinelError
from app.schemas import HealthResponse, ScanResponse, ScanUrlRequest
from app.services.predictor import predictor
from app.services.qr import decode_qr

logger = logging.getLogger("sentinelqr")


@asynccontextmanager
async def lifespan(_: FastAPI):
    predictor.load()
    if predictor.ready:
        logger.info("Model loaded: %s", predictor.meta.get("model_name"))
    else:
        logger.warning(predictor.load_error)
    yield


app = FastAPI(
    title="SentinelQR API",
    version="0.1.0",
    description="Deteksi URL berbahaya di balik kode QR dengan OpenCV, XGBoost, dan TreeSHAP.",
    lifespan=lifespan,
    docs_url="/api/docs",
    redoc_url=None,
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_origin_regex=CORS_ORIGIN_REGEX,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.exception_handler(SentinelError)
async def sentinel_error_handler(_, exc: SentinelError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": {"code": exc.code, "message": exc.message}},
    )


@app.get("/")
async def root() -> dict:
    return {
        "service": "SentinelQR API",
        "docs": "/api/docs",
        "health": "/api/health",
    }


@app.get("/api/health", response_model=HealthResponse)
async def health() -> dict:
    return predictor.health()


@app.get("/api/metrics")
async def metrics() -> dict:
    return await run_in_threadpool(predictor.metrics)


@app.get("/api/model")
async def model_info() -> dict:
    return await run_in_threadpool(predictor.model_info)


@app.post("/api/scan-url", response_model=ScanResponse)
async def scan_url(payload: ScanUrlRequest) -> dict:
    return await run_in_threadpool(predictor.predict_url, payload.url)


@app.post("/api/scan", response_model=ScanResponse)
async def scan(file: UploadFile = File(...)) -> dict:
    if file.content_type not in ALLOWED_CONTENT_TYPES:
        raise SentinelError(
            415,
            "UNSUPPORTED_MEDIA_TYPE",
            "Gunakan gambar PNG, JPG, JPEG, atau WEBP.",
        )

    data = await file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise SentinelError(
            413,
            "FILE_TOO_LARGE",
            "Ukuran berkas melebihi 10 MB.",
        )

    decode_started = time.perf_counter()
    decoded = await run_in_threadpool(decode_qr, data)
    decode_ms = (time.perf_counter() - decode_started) * 1000

    result = await run_in_threadpool(predictor.predict_url, decoded.url)
    result["timing_ms"]["decode"] = decode_ms
    result["timing_ms"]["total"] += decode_ms
    result.update(
        {
            "annotated_image_b64": decoded.annotated_image_b64,
            "image_mime": "image/png",
            "corners": decoded.corners,
            "image_width": decoded.width,
            "image_height": decoded.height,
            "qr_count": decoded.qr_count,
        }
    )
    return result
