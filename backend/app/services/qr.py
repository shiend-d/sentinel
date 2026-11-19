from __future__ import annotations

import base64
import io
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.config import ALLOWED_IMAGE_FORMATS, MAX_IMAGE_PIXELS
from app.errors import SentinelError
from ml.feature_extractor import validate_web_url


@dataclass
class QrDecodeResult:
    url: str
    corners: list[list[float]]
    annotated_image_b64: str
    width: int
    height: int
    qr_count: int


def _inspect_image(data: bytes) -> tuple[int, int, str]:
    try:
        with Image.open(io.BytesIO(data)) as image:
            image_format = (image.format or "").upper()
            width, height = image.size
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise SentinelError(415, "INVALID_IMAGE", "Berkas bukan gambar yang dapat dibaca.") from exc

    if image_format not in ALLOWED_IMAGE_FORMATS:
        raise SentinelError(
            415,
            "UNSUPPORTED_IMAGE",
            "Format gambar tidak didukung. Gunakan PNG, JPG, JPEG, atau WEBP.",
        )
    if width <= 0 or height <= 0:
        raise SentinelError(422, "INVALID_IMAGE", "Dimensi gambar tidak valid.")
    if width * height > MAX_IMAGE_PIXELS:
        raise SentinelError(
            413,
            "IMAGE_TOO_LARGE",
            "Resolusi gambar terlalu besar. Maksimal 25 megapiksel.",
        )
    return width, height, image_format


def _as_text(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _as_points(points) -> np.ndarray | None:
    if points is None:
        return None
    try:
        array = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    except (TypeError, ValueError):
        return None
    return array if len(array) >= 4 else None


def _detect(detector: cv2.QRCodeDetector, image: np.ndarray) -> tuple[str, np.ndarray | None, int]:
    try:
        value, points, _ = detector.detectAndDecode(image)
    except cv2.error:
        value, points = "", None
    if value:
        return _as_text(value), _as_points(points), 1

    try:
        ok, decoded, points_multi, _ = detector.detectAndDecodeMulti(image)
    except cv2.error:
        ok, decoded, points_multi = False, (), None
    if ok and decoded:
        non_empty = [item for item in decoded if item]
        for index, item in enumerate(decoded):
            if item:
                points = None
                if points_multi is not None and len(points_multi) > index:
                    points = points_multi[index]
                return _as_text(item), _as_points(points), max(1, len(non_empty))
    return "", None, 0


def _decode_url(image: np.ndarray, detector: cv2.QRCodeDetector) -> tuple[str, np.ndarray | None, int]:
    value, points, count = _detect(detector, image)
    if value:
        return value, points, count

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    value, points, count = _detect(detector, gray)
    if value:
        return value, points, count

    # Small or low-contrast QR codes often decode after a modest upscale.
    upscaled = cv2.resize(gray, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    value, points, count = _detect(detector, upscaled)
    if value:
        if points is not None:
            points = points / 1.5
        return value, points, count

    return "", None, 0


def _annotate(image: np.ndarray, points: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
    annotated = image.copy()
    if points is None:
        return annotated, None

    height, width = annotated.shape[:2]
    thickness = max(2, int(max(width, height) / 400))
    polygon = points.reshape(-1, 1, 2).astype(np.int32)
    cv2.polylines(annotated, [polygon], True, (34, 197, 94), thickness, cv2.LINE_AA)

    label_x = int(points[:, 0].min())
    label_y = int(points[:, 1].min()) - 10
    cv2.putText(
        annotated,
        "QR",
        (max(4, label_x), max(20, label_y)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (34, 197, 94),
        2,
        cv2.LINE_AA,
    )

    max_dimension = 1600
    scale = min(1.0, max_dimension / max(width, height))
    if scale < 1.0:
        annotated = cv2.resize(
            annotated,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        points = points * scale
    return annotated, points


def decode_qr(data: bytes) -> QrDecodeResult:
    if not data:
        raise SentinelError(422, "EMPTY_FILE", "Berkas gambar kosong.")

    _inspect_image(data)
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise SentinelError(415, "INVALID_IMAGE", "Gambar tidak dapat didekode.")

    detector = cv2.QRCodeDetector()
    value, points, count = _decode_url(image, detector)
    if not value:
        raise SentinelError(
            422,
            "QR_NOT_FOUND",
            "Kode QR tidak ditemukan. Pastikan gambar tajam, QR terlihat utuh, dan pencahayaan cukup.",
        )

    ok, reason = validate_web_url(value)
    if not ok:
        raise SentinelError(422, "NOT_A_WEB_URL", reason)

    annotated, out_points = _annotate(image, points)
    encoded_ok, encoded = cv2.imencode(".png", annotated)
    if not encoded_ok:
        raise SentinelError(500, "IMAGE_ENCODE_FAILED", "Gagal membuat gambar beranotasi.")

    height, width = annotated.shape[:2]
    corners = out_points.tolist() if out_points is not None else []
    return QrDecodeResult(
        url=value,
        corners=[[float(x), float(y)] for x, y in corners],
        annotated_image_b64=base64.b64encode(encoded.tobytes()).decode("ascii"),
        width=int(width),
        height=int(height),
        qr_count=int(count or 1),
    )
