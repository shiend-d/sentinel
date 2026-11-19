"""Lexical URL features shared by training and inference.

Keeping one implementation here is deliberate: if training and inference
disagree about normalization or feature order, the model silently degrades.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from typing import TypedDict
from urllib.parse import urlsplit

FEATURE_NAMES: tuple[str, ...] = (
    "url_length",
    "hostname_length",
    "path_length",
    "count_dots",
    "count_hyphens",
    "count_at",
    "count_question",
    "count_percent",
    "count_equal",
    "count_digits",
    "count_subdirs",
    "has_ip_address",
    "is_shortened",
    "suspicious_keywords_count",
    "shannon_entropy",
)

SHORTENER_DOMAINS: frozenset[str] = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "s.id",
        "t.co",
        "goo.gl",
        "is.gd",
        "cutt.ly",
        "rb.gy",
        "ow.ly",
        "shorturl.at",
        "rebrand.ly",
        "tiny.cc",
        "bit.do",
        "lnkd.in",
        "buff.ly",
        "adf.ly",
        "bl.ink",
    }
)

SUSPICIOUS_KEYWORDS: tuple[str, ...] = (
    # Credential harvesting / account takeover
    "login",
    "signin",
    "sign-in",
    "verify",
    "verifikasi",
    "verification",
    "update",
    "secure",
    "account",
    "akun",
    "password",
    "passwd",
    "confirm",
    "validation",
    # Indonesian financial lures
    "dana",
    "ovo",
    "gopay",
    "shopeepay",
    "bri",
    "bca",
    "bni",
    "mandiri",
    "bsi",
    "bank",
    "wallet",
    "promo",
    "hadiah",
    "gratis",
    "kaget",
    # Malware delivery / cracking lures
    "download",
    "install",
    "setup",
    "free",
    "crack",
    "keygen",
    "serial",
    "apk",
    "exe",
    "zip",
    "rar",
    "driver",
    "activator",
)

_CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
_WEB_SCHEME = re.compile(r"^([a-z][a-z0-9+.-]*):", re.IGNORECASE)


class FeatureVector(TypedDict):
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


def normalize_url(raw: str) -> str:
    """Canonical form used by the model.

    Lowercase, then strip the scheme and a leading ``www.``. The protocol is
    removed on purpose: the dataset has a strong protocol bias, and the model
    should learn domain/path structure instead of ``http`` vs ``https``.
    """

    value = (raw or "").strip()
    if not value:
        return ""
    value = re.sub(r"^https?://", "", value, flags=re.IGNORECASE)
    value = re.sub(r"^www\.", "", value, flags=re.IGNORECASE)
    return value.lower()


def _split(normalized: str):
    """Parse a scheme-less URL without letting urlsplit treat it as a path."""

    if not normalized:
        return urlsplit("//")
    candidate = normalized if normalized.startswith("//") or "://" in normalized else f"//{normalized}"
    try:
        return urlsplit(candidate)
    except ValueError:
        return urlsplit("//")


def _hostname(parsed) -> str:
    try:
        return (parsed.hostname or "").strip("[]").lower()
    except ValueError:
        return ""


def _entropy(value: str) -> float:
    if not value:
        return 0.0
    length = len(value)
    counts = Counter(value)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _is_ip(hostname: str) -> int:
    if not hostname:
        return 0
    try:
        ipaddress.ip_address(hostname)
        return 1
    except ValueError:
        return 0


def _is_shortened(hostname: str) -> int:
    if not hostname:
        return 0
    return int(any(hostname == domain or hostname.endswith(f".{domain}") for domain in SHORTENER_DOMAINS))


def extract_features(raw: str) -> FeatureVector:
    """Extract the 15 numeric features. Never returns NaN."""

    normalized = normalize_url(raw)
    parsed = _split(normalized)
    hostname = _hostname(parsed)
    path = parsed.path or ""
    text = normalized

    return FeatureVector(
        url_length=len(text),
        hostname_length=len(hostname),
        path_length=len(path),
        count_dots=text.count("."),
        count_hyphens=text.count("-"),
        count_at=text.count("@"),
        count_question=text.count("?"),
        count_percent=text.count("%"),
        count_equal=text.count("="),
        count_digits=sum(char.isdigit() for char in text),
        count_subdirs=path.count("/"),
        has_ip_address=_is_ip(hostname),
        is_shortened=_is_shortened(hostname),
        suspicious_keywords_count=sum(text.count(keyword) for keyword in SUSPICIOUS_KEYWORDS),
        shannon_entropy=float(_entropy(text)),
    )


def features_to_vector(features: FeatureVector) -> list[float]:
    return [float(features[name]) for name in FEATURE_NAMES]


def validate_web_url(text: str) -> tuple[bool, str]:
    """Return (ok, reason). Rejects non-web QR payloads early."""

    value = (text or "").strip()
    if not value:
        return False, "Kode QR tidak berisi teks."
    if _CONTROL_CHARS.search(value):
        return False, "Teks hasil dekode mengandung karakter kontrol."
    if any(char.isspace() for char in value):
        return False, "Teks hasil dekode bukan URL web yang valid."

    scheme_match = _WEB_SCHEME.match(value)
    if scheme_match and scheme_match.group(1).lower() not in {"http", "https"}:
        return False, "Kode QR bukan tautan web (bukan http/https)."

    normalized = normalize_url(value)
    parsed = _split(normalized)
    hostname = _hostname(parsed)
    if not hostname:
        return False, "Teks hasil dekode bukan URL web yang valid."
    if "." not in hostname and not _is_ip(hostname):
        return False, "Teks hasil dekode tidak memiliki nama domain yang valid."
    return True, ""
