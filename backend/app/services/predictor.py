from __future__ import annotations

import json
import re
import time
from typing import Any

import numpy as np
from xgboost import DMatrix, XGBClassifier

from app.config import METRICS_PATH, MODEL_META_PATH, MODEL_PATH
from app.errors import SentinelError
from ml.feature_extractor import (
    FEATURE_NAMES,
    SUSPICIOUS_KEYWORDS,
    extract_features,
    features_to_vector,
    normalize_url,
    validate_web_url,
)

EXPLANATION_NOTE = (
    "Nilai kontribusi adalah TreeSHAP dalam skala log-odds. Nilai positif "
    "mendorong vonis berbahaya; nilai negatif menahan vonis tersebut."
)


def _number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:.2f}"


def _reason_text(feature: str, value: float, direction: str) -> str:
    number = _number(value)
    if direction == "risk":
        templates = {
            "url_length": f"URL panjang ({number} karakter).",
            "hostname_length": f"Nama domain panjang ({number} karakter).",
            "path_length": f"Path URL panjang ({number} karakter).",
            "count_dots": f"Banyak titik/subdomain ({number}).",
            "count_hyphens": f"Banyak tanda hubung ({number}), pola umum domain tiruan.",
            "count_at": "Mengandung simbol @ yang dapat mengaburkan domain asli.",
            "count_question": f"Banyak parameter query ({number}).",
            "count_percent": f"Banyak karakter ter-encode ({number}).",
            "count_equal": f"Banyak parameter ({number}).",
            "count_digits": f"Banyak karakter angka ({number}).",
            "count_subdirs": f"Banyak subdirektori ({number}).",
            "has_ip_address": "Domain berupa alamat IP langsung.",
            "is_shortened": "Menggunakan layanan penyingkat tautan.",
            "suspicious_keywords_count": f"Mengandung {number} kata kunci sensitif/umpan.",
            "shannon_entropy": f"Entropi karakter tinggi ({value:.2f}), indikasi string acak.",
        }
    else:
        templates = {
            "url_length": f"Panjang URL wajar ({number} karakter).",
            "hostname_length": f"Nama domain pendek ({number} karakter).",
            "path_length": f"Path URL pendek ({number} karakter).",
            "count_dots": "Jumlah titik/subdomain wajar.",
            "count_hyphens": "Tidak banyak tanda hubung.",
            "count_at": "Tidak mengandung simbol @.",
            "count_question": "Tidak banyak parameter query.",
            "count_percent": "Tidak banyak karakter ter-encode.",
            "count_equal": "Tidak banyak parameter.",
            "count_digits": "Tidak banyak karakter angka.",
            "count_subdirs": "Kedalaman path wajar.",
            "has_ip_address": "Menggunakan nama domain, bukan alamat IP langsung.",
            "is_shortened": "Tidak memakai layanan penyingkat tautan.",
            "suspicious_keywords_count": "Tidak ditemukan kata kunci umpan.",
            "shannon_entropy": f"Entropi karakter rendah ({value:.2f}).",
        }
    return templates.get(feature, f"Kontribusi fitur {feature}.")


class Predictor:
    def __init__(self) -> None:
        self.model: XGBClassifier | None = None
        self.booster: Any = None
        self.meta: dict[str, Any] = {}
        self.load_error: str | None = "Model belum dimuat."

    @property
    def ready(self) -> bool:
        return self.model is not None and self.booster is not None

    def load(self) -> None:
        if not MODEL_PATH.exists():
            self.model = None
            self.booster = None
            self.load_error = (
                f"Model belum ada di {MODEL_PATH}. Jalankan `npm run train` terlebih dahulu."
            )
            return
        if not MODEL_META_PATH.exists():
            self.model = None
            self.booster = None
            self.load_error = f"Metadata model belum ada di {MODEL_META_PATH}."
            return

        try:
            model = XGBClassifier()
            model.load_model(str(MODEL_PATH))
            meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
            feature_names = tuple(meta.get("feature_names", []))
            if feature_names != FEATURE_NAMES:
                raise ValueError(
                    "Urutan fitur pada model_meta.json tidak cocok dengan feature_extractor.py."
                )
            self.model = model
            self.booster = model.get_booster()
            self.meta = meta
            self.load_error = None
        except Exception as exc:  # keep the API alive; /health explains the problem
            self.model = None
            self.booster = None
            self.meta = {}
            self.load_error = f"Gagal memuat model: {exc}"

    def health(self) -> dict[str, Any]:
        if not self.ready:
            return {
                "status": "degraded",
                "model_loaded": False,
                "message": self.load_error or "Model belum dimuat.",
            }
        return {
            "status": "ok",
            "model_loaded": True,
            "model_name": self.meta.get("model_name"),
            "feature_count": len(FEATURE_NAMES),
            "threshold": float(self.meta.get("threshold", 0.5)),
            "trained_at": self.meta.get("trained_at"),
            "message": None,
        }

    def _require_ready(self) -> None:
        if not self.ready:
            raise SentinelError(
                503,
                "MODEL_NOT_READY",
                "Model belum tersedia. Jalankan `npm run train` dari root proyek, lalu muat ulang backend.",
            )

    def metrics(self) -> dict[str, Any]:
        if not METRICS_PATH.exists():
            raise SentinelError(
                503,
                "METRICS_NOT_READY",
                "metrics.json belum ada. Jalankan pipeline training terlebih dahulu.",
            )
        return json.loads(METRICS_PATH.read_text(encoding="utf-8"))

    def model_info(self) -> dict[str, Any]:
        return dict(self.meta)

    def _top_reasons(
        self,
        features: dict[str, float],
        contributions: list[dict[str, Any]],
        verdict: str,
    ) -> list[dict[str, Any]]:
        positive = sorted(
            (item for item in contributions if item["shap"] > 0.05),
            key=lambda item: item["shap"],
            reverse=True,
        )[:4]
        protective = sorted(
            (item for item in contributions if item["shap"] < -0.05),
            key=lambda item: item["shap"],
        )[:3]

        if verdict == "BERBAHAYA":
            selected = [(item, "risk") for item in positive]
            if not selected:
                return [
                    {
                        "tone": "warn",
                        "text": "Tidak ada faktor risiko dominan, tetapi skor gabungan melewati ambang.",
                        "feature": None,
                        "shap": None,
                    }
                ]
        else:
            selected = [(item, "protective") for item in protective]
            if not selected:
                return [
                    {
                        "tone": "ok",
                        "text": "Tidak ditemukan faktor risiko dominan pada struktur URL.",
                        "feature": None,
                        "shap": None,
                    }
                ]

        return [
            {
                "tone": "danger" if direction == "risk" else "ok",
                "text": _reason_text(item["feature"], features[item["feature"]], direction),
                "feature": item["feature"],
                "shap": float(item["shap"]),
            }
            for item, direction in selected
        ]

    def _context(self, url: str, features: dict[str, float]) -> dict[str, Any]:
        normalized = normalize_url(url)
        keywords = sorted({keyword for keyword in SUSPICIOUS_KEYWORDS if keyword in normalized})
        insecure = bool(re.match(r"^http://", url.strip(), re.IGNORECASE))

        notes: list[str] = []
        if insecure:
            notes.append(
                "Protokol HTTP tidak terenkripsi. Skema tidak dipakai sebagai fitur model "
                "karena sudah dinormalisasi; ini catatan konteks."
            )
        if features["is_shortened"]:
            notes.append("Layanan penyingkat tautan menyembunyikan tujuan akhir.")
        if features["has_ip_address"]:
            notes.append("Domain menggunakan alamat IP langsung, bukan nama domain.")
        if keywords:
            notes.append("Kata kunci ditemukan: " + ", ".join(keywords) + ".")

        return {
            "insecure_protocol": insecure,
            "is_shortened": bool(features["is_shortened"]),
            "has_ip_address": bool(features["has_ip_address"]),
            "keywords": keywords,
            "notes": notes,
        }

    def predict_url(self, url: str) -> dict[str, Any]:
        self._require_ready()
        ok, reason = validate_web_url(url)
        if not ok:
            raise SentinelError(422, "NOT_A_WEB_URL", reason)

        started = time.perf_counter()
        features_started = time.perf_counter()
        features = extract_features(url)
        features_ms = (time.perf_counter() - features_started) * 1000
        vector = np.asarray([features_to_vector(features)], dtype=np.float64)

        inference_started = time.perf_counter()
        probability = float(self.model.predict_proba(vector)[0, 1])
        inference_ms = (time.perf_counter() - inference_started) * 1000

        explain_started = time.perf_counter()
        contributions = self.booster.predict(DMatrix(vector), pred_contribs=True)[0]
        shap_values = np.asarray(contributions[:-1], dtype=np.float64)
        base_value = float(contributions[-1])
        explain_ms = (time.perf_counter() - explain_started) * 1000

        threshold = float(self.meta.get("threshold", 0.5))
        verdict = "BERBAHAYA" if probability >= threshold else "TIDAK TERINDIKASI"
        absolute_total = float(np.abs(shap_values).sum()) or 1.0
        contribution_items = [
            {
                "feature": name,
                "value": float(features[name]),
                "shap": float(shap),
                "share": float(abs(shap) / absolute_total),
            }
            for name, shap in zip(FEATURE_NAMES, shap_values)
        ]

        total_ms = (time.perf_counter() - started) * 1000
        return {
            "url": url.strip(),
            "normalized_url": normalize_url(url),
            "verdict": verdict,
            "probability": probability,
            "threshold": threshold,
            "model": {
                "name": self.meta.get("model_name", "XGBoost"),
                "feature_count": len(FEATURE_NAMES),
                "threshold": threshold,
                "trained_at": self.meta.get("trained_at"),
            },
            "features": features,
            "explanation": {
                "method": "tree_shap_pred_contribs",
                "base_value_logit": base_value,
                "contributions": contribution_items,
                "top_reasons": self._top_reasons(features, contribution_items, verdict),
                "note": EXPLANATION_NOTE,
            },
            "context": self._context(url, features),
            "timing_ms": {
                "decode": 0.0,
                "features": features_ms,
                "inference": inference_ms,
                "explain": explain_ms,
                "total": total_ms,
            },
        }


predictor = Predictor()
