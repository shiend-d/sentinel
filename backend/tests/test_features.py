from __future__ import annotations

import math

from ml.feature_extractor import (
    FEATURE_NAMES,
    extract_features,
    features_to_vector,
    normalize_url,
    validate_web_url,
)


def test_normalize_strips_scheme_www_and_lowercases() -> None:
    assert normalize_url("  HTTPS://WWW.Example.COM/Path?Q=1  ") == "example.com/path?q=1"
    assert normalize_url("http://bit.ly/abc") == "bit.ly/abc"
    assert normalize_url("www.example.com") == "example.com"
    assert normalize_url("") == ""


def test_vector_has_all_features_and_is_finite() -> None:
    features = extract_features("https://portal-akademik-sso.vercel.app/login")
    vector = features_to_vector(features)
    assert len(vector) == 15
    assert tuple(features) == FEATURE_NAMES
    assert all(math.isfinite(value) for value in vector)


def test_raw_ip_and_keywords_are_detected() -> None:
    features = extract_features("http://103.45.12.8/dana-kaget/verifikasi-akun")
    assert features["has_ip_address"] == 1
    assert features["count_hyphens"] == 2
    assert features["suspicious_keywords_count"] >= 3


def test_shortener_and_hyphen_features() -> None:
    features = extract_features("https://bit.ly/jadwal-seminar-unsil")
    assert features["is_shortened"] == 1
    assert features["count_hyphens"] == 2


def test_hostname_and_path_are_separated() -> None:
    features = extract_features("https://example.com/a/b/c?x=1")
    assert features["hostname_length"] == len("example.com")
    assert features["path_length"] == len("/a/b/c")
    assert features["count_subdirs"] == 3


def test_entropy_is_zero_for_empty_and_positive_for_url() -> None:
    assert extract_features("")["shannon_entropy"] == 0.0
    assert extract_features("https://example.com")["shannon_entropy"] > 0.0


def test_validate_accepts_web_urls_and_scheme_less_domains() -> None:
    for url in (
        "https://example.com",
        "http://103.45.12.8/path",
        "example.com/path?q=1",
        "https://www.kemdikbud.go.id",
    ):
        ok, reason = validate_web_url(url)
        assert ok, (url, reason)


def test_validate_rejects_non_web_payloads() -> None:
    for payload in (
        "WIFI:S:Lab;T:WPA;P:secret;;",
        "mailto:someone@example.com",
        "BEGIN:VCARD\nVERSION:3.0",
        "not a url with spaces",
        "",
    ):
        ok, _ = validate_web_url(payload)
        assert not ok, payload
