"""Recompute evaluation at a balanced operating point without retraining.

The original model was tuned for recall >= 0.93, which produced a very low
threshold (0.32) and many false positives. This script switches the saved
model and metrics to the F1-max operating point (0.46) so the demo is
balanced, while keeping the same trained weights.

Run:
    bash scripts/nix-python.sh -m scripts.set_balanced_threshold
"""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score
from xgboost import XGBClassifier

from app.config import METRICS_PATH, MODEL_META_PATH, MODEL_PATH, RANDOM_FOREST_PATH, ROOT
from ml.feature_extractor import extract_features, features_to_vector
from ml.test_cases import TEST_CASES

THRESHOLD = 0.46
DATA_DIR = ROOT / "backend" / "data" / "processed"


def metrics_block(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "threshold": float(threshold),
        "accuracy": float((tp + tn) / (tp + tn + fp + fn)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "support": {"benign": int(tn + fp), "malicious": int(fn + tp)},
    }


def main() -> None:
    test = pd.read_csv(DATA_DIR / "test.csv", dtype={"url": str, "normalized_url": str, "label": int})
    matrix = np.asarray(
        [features_to_vector(extract_features(url)) for url in test["url"]],
        dtype=np.float64,
    )
    labels = test["label"].to_numpy(dtype=np.int64)

    xgb = XGBClassifier()
    xgb.load_model(str(MODEL_PATH))
    rf = joblib.load(RANDOM_FOREST_PATH)

    xgb_probability = xgb.predict_proba(matrix)[:, 1]
    rf_probability = rf.predict_proba(matrix)[:, 1]
    xgb_metrics = metrics_block(labels, xgb_probability, THRESHOLD)
    rf_metrics = metrics_block(labels, rf_probability, THRESHOLD)

    test_cases = []
    for case in TEST_CASES:
        vector = np.asarray(
            [features_to_vector(extract_features(case["url"]))],
            dtype=np.float64,
        )
        probability = float(xgb.predict_proba(vector)[0, 1])
        predicted = int(probability >= THRESHOLD)
        outcome = {
            (0, 0): "TN",
            (0, 1): "FP",
            (1, 1): "TP",
            (1, 0): "FN",
        }[(case["expected"], predicted)]
        test_cases.append(
            {
                **case,
                "predicted": predicted,
                "probability": probability,
                "outcome": outcome,
            }
        )

    meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
    meta["threshold"] = THRESHOLD
    meta["threshold_selection"] = "balanced_max_f1"
    MODEL_META_PATH.write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metrics["models"]["xgboost"]["test"] = xgb_metrics
    metrics["models"]["xgboost"]["threshold_selection"] = "balanced_max_f1"
    metrics["models"]["random_forest"]["test"] = rf_metrics
    metrics["models"]["random_forest"]["threshold_selection"] = "balanced_max_f1"
    metrics["test_cases"] = test_cases
    metrics["threshold_note"] = (
        "Threshold 0.46 dipilih pada titik F1 maksimum untuk menyeimbangkan "
        "precision dan recall. Metrik validation pada payload ini berasal dari "
        "tahap pemilihan threshold awal."
    )
    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"threshold {THRESHOLD}")
    print("xgboost", {k: round(xgb_metrics[k], 4) for k in ("accuracy", "precision", "recall", "f1")})
    print("rf     ", {k: round(rf_metrics[k], 4) for k in ("accuracy", "precision", "recall", "f1")})
    for case in test_cases:
        print(case["code"], case["outcome"], round(case["probability"], 3))


if __name__ == "__main__":
    main()
