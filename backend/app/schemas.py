from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ScanUrlRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=4096)


class FeatureVectorModel(BaseModel):
    url_length: int
    hostname_length: int
    path_length: int
    count_dots: int
    count_hyphens: int
    count_at: int
    count_question: int
    count_percent: int
    count_equal: int
    count_digits: int
    count_subdirs: int
    has_ip_address: int
    is_shortened: int
    suspicious_keywords_count: int
    shannon_entropy: float


class ShapContribution(BaseModel):
    feature: str
    value: float
    shap: float
    share: float


class Reason(BaseModel):
    tone: Literal["danger", "warn", "ok"]
    text: str
    feature: str | None = None
    shap: float | None = None


class Explanation(BaseModel):
    method: str
    base_value_logit: float
    contributions: list[ShapContribution]
    top_reasons: list[Reason]
    note: str


class Context(BaseModel):
    insecure_protocol: bool
    is_shortened: bool
    has_ip_address: bool
    keywords: list[str]
    notes: list[str]


class Timing(BaseModel):
    decode: float
    features: float
    inference: float
    explain: float
    total: float


class ModelInfo(BaseModel):
    name: str
    feature_count: int
    threshold: float
    trained_at: str | None = None


class ScanResponse(BaseModel):
    url: str
    normalized_url: str
    verdict: Literal["BERBAHAYA", "TIDAK TERINDIKASI"]
    probability: float
    threshold: float
    model: ModelInfo
    features: FeatureVectorModel
    explanation: Explanation
    context: Context
    timing_ms: Timing
    annotated_image_b64: str | None = None
    image_mime: str | None = None
    corners: list[list[float]] | None = None
    image_width: int | None = None
    image_height: int | None = None
    qr_count: int | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str | None = None
    feature_count: int | None = None
    threshold: float | None = None
    trained_at: str | None = None
    message: str | None = None
