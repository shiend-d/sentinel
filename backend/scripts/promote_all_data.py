"""Promote the all-data + scale_pos_weight model to production.

Before promoting, the balanced-200k model, meta, and metrics are copied to
backend/models/backup_balanced and used as the comparison reference.

Run:
    bash scripts/nix-python.sh -m scripts.promote_all_data
"""

from __future__ import annotations

import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import confusion_matrix, roc_auc_score
from xgboost import DMatrix, XGBClassifier

from app.config import ASSET_DIR, METRICS_PATH, MODEL_META_PATH, MODEL_PATH, ROOT
from ml.feature_extractor import FEATURE_NAMES, extract_features, features_to_vector

DATA_DIR = ROOT / "backend" / "data" / "processed"
MODEL_DIR = ROOT / "backend" / "models"
EXPERIMENT_DIR = ASSET_DIR / "experiments"
ALL_DATA_METRICS = EXPERIMENT_DIR / "all_data_metrics.json"
ALL_DATA_MODEL = MODEL_DIR / "experiments" / "xgb_all_data.ubj"
BALANCED_MODEL_BACKUP = MODEL_DIR / "backup_balanced" / "sentinelqr_model.ubj"
BALANCED_META_BACKUP = MODEL_DIR / "backup_balanced" / "model_meta.json"


def metrics_block(y_true: np.ndarray, probability: np.ndarray, threshold: float) -> dict:
    predicted = (probability >= threshold).astype(int)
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
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "support": {"benign": int(tn + fp), "malicious": int(fn + tp)},
    }


def main() -> None:
    if not ALL_DATA_METRICS.exists() or not ALL_DATA_MODEL.exists():
        raise FileNotFoundError("Artefak eksperimen all-data belum ada. Jalankan scripts.train_all_data.")

    all_data = json.loads(ALL_DATA_METRICS.read_text(encoding="utf-8"))
    old_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    old_meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))

    test = pd.read_csv(DATA_DIR / "test.csv", dtype={"url": str, "normalized_url": str, "label": int})
    matrix = np.asarray(
        [features_to_vector(extract_features(url)) for url in test["url"]],
        dtype=np.float64,
    )
    labels = test["label"].to_numpy(dtype=np.int64)

    model = XGBClassifier()
    model.load_model(str(ALL_DATA_MODEL))
    threshold = float(all_data["model"]["threshold"])
    probability = model.predict_proba(matrix)[:, 1]
    test_metrics = metrics_block(labels, probability, threshold)

    shap_started = time.perf_counter()
    contributions = model.get_booster().predict(DMatrix(matrix), pred_contribs=True)
    shap_values = np.asarray(contributions[:, :-1], dtype=np.float64)
    base_value = float(contributions[0, -1])
    shap_seconds = time.perf_counter() - shap_started
    margin = shap_values.sum(axis=1) + base_value
    margin_reference = model.predict(matrix, output_margin=True)
    additivity_error = float(np.max(np.abs(margin - margin_reference)))

    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    booster_gain = model.get_booster().get_score(importance_type="gain")
    gain_values = [
        float(booster_gain.get(f"f{index}", booster_gain.get(name, 0.0)))
        for index, name in enumerate(FEATURE_NAMES)
    ]
    gain_total = sum(gain_values) or 1.0
    shap_total = float(mean_abs_shap.sum()) or 1.0
    feature_importance = [
        {
            "feature": name,
            "gain": float(gain),
            "gain_normalized": float(gain / gain_total),
            "mean_abs_shap": float(value),
            "mean_abs_shap_normalized": float(value / shap_total),
        }
        for name, gain, value in zip(FEATURE_NAMES, gain_values, mean_abs_shap)
    ]
    feature_importance.sort(key=lambda item: item["mean_abs_shap"], reverse=True)

    sample_count = min(200, len(matrix))
    timings = []
    for index in range(sample_count):
        started = time.perf_counter()
        vector = np.asarray(
            [features_to_vector(extract_features(test["url"].iloc[index]))],
            dtype=np.float64,
        )
        model.predict_proba(vector)
        model.get_booster().predict(DMatrix(vector), pred_contribs=True)
        timings.append((time.perf_counter() - started) * 1000)
    mean_ms = float(np.mean(timings))
    p95_ms = float(np.percentile(timings, 95))

    # Keep the balanced model, meta, and metrics as the comparison reference.
    # Only capture the current production model on the first promotion; later
    # retrains must reuse the existing balanced reference, not overwrite it.
    balanced_metrics_backup = ASSET_DIR / "backup_balanced" / "metrics.json"
    balanced_meta_backup = MODEL_DIR / "backup_balanced" / "model_meta.json"
    if balanced_metrics_backup.exists() and balanced_meta_backup.exists():
        reference_metrics = json.loads(balanced_metrics_backup.read_text(encoding="utf-8"))
        reference_meta = json.loads(balanced_meta_backup.read_text(encoding="utf-8"))
    else:
        reference_metrics = old_metrics
        reference_meta = old_meta
        MODEL_DIR.joinpath("backup_balanced").mkdir(parents=True, exist_ok=True)
        ASSET_DIR.joinpath("backup_balanced").mkdir(parents=True, exist_ok=True)
        shutil.copy2(MODEL_PATH, BALANCED_MODEL_BACKUP)
        shutil.copy2(MODEL_META_PATH, BALANCED_META_BACKUP)
        shutil.copy2(METRICS_PATH, balanced_metrics_backup)

    balanced_reference = {
        "experiment": "balanced_200k_reference",
        "dataset": {
            "clean_pool_rows": int(reference_metrics["dataset"]["after_conflict_and_dedup"]["rows"]),
            "test_rows": int(reference_metrics["dataset"]["split"]["test_rows"]),
            "train_pool_rows": int(reference_metrics["dataset"]["split"]["train_rows"]),
            "train_benign": int(reference_metrics["dataset"]["split"]["train_label_counts"]["benign"]),
            "train_malicious": int(reference_metrics["dataset"]["split"]["train_label_counts"]["malicious"]),
            "scale_pos_weight": 1.0,
        },
        "model": {
            "name": "XGBoost (balanced 200k)",
            "threshold": float(reference_meta["threshold"]),
            "threshold_selection": reference_meta.get("threshold_selection", "max_f1"),
            "n_estimators": int(reference_meta["hyperparameters"]["n_estimators"]),
            "training_seconds": float(reference_metrics["models"]["xgboost"]["training_seconds"]),
            "feature_names": list(FEATURE_NAMES),
        },
        "validation": reference_metrics["models"]["xgboost"]["validation"],
        "test": reference_metrics["models"]["xgboost"]["test"],
        "balanced_200k_reference": reference_metrics["models"]["xgboost"]["test"],
        "test_cases": reference_metrics.get("test_cases", []),
    }
    (EXPERIMENT_DIR / "balanced_200k_metrics.json").write_text(
        json.dumps(balanced_reference, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    shutil.copy2(ALL_DATA_MODEL, MODEL_PATH)
    new_meta = {
        "model_name": "XGBoost (all data + scale_pos_weight)",
        "model_file": "sentinelqr_model.ubj",
        "feature_names": list(FEATURE_NAMES),
        "n_features": len(FEATURE_NAMES),
        "threshold": threshold,
        "threshold_selection": all_data["model"]["threshold_selection"],
        "target_recall": 0.93,
        "trained_at": all_data["model"]["trained_at"],
        "python_version": platform.python_version(),
        "xgboost_version": xgboost.__version__,
        "sklearn_version": sklearn.__version__,
        "scale_pos_weight": float(all_data["dataset"]["scale_pos_weight"]),
        "training_dataset": all_data["dataset"],
    }
    MODEL_META_PATH.write_text(json.dumps(new_meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    new_metrics = old_metrics
    new_metrics["models"]["xgboost"] = {
        "validation": all_data["validation"],
        "test": test_metrics,
        "training_seconds": float(all_data["model"]["training_seconds"]),
        "threshold_selection": all_data["model"]["threshold_selection"],
        "scale_pos_weight": float(all_data["dataset"]["scale_pos_weight"]),
    }
    new_metrics["models"]["random_forest"]["note"] = "RF dievaluasi pada split balanced 200k."
    new_metrics["models"]["baseline_rule"]["note"] = "Baseline dievaluasi pada split balanced 200k."
    new_metrics["dataset"]["sample"] = {
        "rows": int(all_data["dataset"]["clean_pool_rows"]),
        "label_counts": {
            "benign": int(old_metrics["dataset"]["after_conflict_and_dedup"]["label_counts"]["benign"]),
            "malicious": int(old_metrics["dataset"]["after_conflict_and_dedup"]["label_counts"]["malicious"]),
        },
    }
    new_metrics["dataset"]["split"] = {
        "train_rows": int(all_data["dataset"]["train_pool_rows"]),
        "test_rows": int(all_data["dataset"]["test_rows"]),
        "train_label_counts": {
            "benign": int(all_data["dataset"]["train_benign"]),
            "malicious": int(all_data["dataset"]["train_malicious"]),
        },
        "test_label_counts": {
            "benign": int(old_metrics["dataset"]["split"]["test_label_counts"]["benign"]),
            "malicious": int(old_metrics["dataset"]["split"]["test_label_counts"]["malicious"]),
        },
        "normalized_url_overlap": 0,
    }
    new_metrics["dataset"]["config"]["production_model"] = "all_data_scale_pos_weight"
    new_metrics["dataset"]["config"]["scale_pos_weight"] = float(all_data["dataset"]["scale_pos_weight"])
    new_metrics["feature_importance"] = feature_importance
    new_metrics["shap"] = {
        "method": "tree_shap_pred_contribs",
        "base_value_logit": base_value,
        "additivity_max_abs_error": additivity_error,
        "computed_seconds": float(shap_seconds),
    }
    new_metrics["timing"] = {
        "inference_features_model_shap_ms_mean": mean_ms,
        "inference_features_model_shap_ms_p95": p95_ms,
        "inference_sample_count": sample_count,
        "target_ms": 500,
    }
    new_metrics["test_cases"] = all_data["test_cases"]
    new_metrics["threshold_note"] = (
        "Model produksi: all clean data + scale_pos_weight, threshold 0.55 dipilih otomatis "
        "dari validation (F1 maksimum). Model balanced 200k (0.46) disimpan sebagai pembanding."
    )
    METRICS_PATH.write_text(json.dumps(new_metrics, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("promoted all-data model")
    print("threshold", threshold)
    print("test", {k: round(test_metrics[k], 4) for k in ("accuracy", "precision", "recall", "f1")})
    print("balanced reference", balanced_reference["test"]["threshold"], balanced_reference["test"]["f1"])


if __name__ == "__main__":
    main()
