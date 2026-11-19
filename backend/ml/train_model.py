"""Train, tune, evaluate, and explain SentinelQR's URL classifier.

Usage (from backend/):
    uv run python -m ml.train_model
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import DMatrix, XGBClassifier

from ml.feature_extractor import FEATURE_NAMES, extract_features, features_to_vector
from ml.test_cases import TEST_CASES

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "backend" / "data" / "processed"
MODEL_DIR = ROOT / "backend" / "models"
ASSET_DIR = ROOT / "backend" / "assets"

TARGET_RECALL = 0.93
RANDOM_STATE = 42


def load_split() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"
    stats_path = DATA_DIR / "stats.json"
    if not train_path.exists() or not test_path.exists() or not stats_path.exists():
        raise FileNotFoundError(
            "Split belum ada. Jalankan `uv run python -m ml.prepare_dataset` lebih dulu."
        )
    train = pd.read_csv(train_path, dtype={"url": str, "normalized_url": str, "label": int})
    test = pd.read_csv(test_path, dtype={"url": str, "normalized_url": str, "label": int})
    with stats_path.open(encoding="utf-8") as handle:
        stats = json.load(handle)
    return train, test, stats


def build_matrix(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(
        [features_to_vector(extract_features(url)) for url in frame["url"]],
        dtype=np.float64,
    )
    labels = frame["label"].to_numpy(dtype=np.int64)
    return matrix, labels


def threshold_table(y_true: np.ndarray, probabilities: np.ndarray) -> list[dict]:
    rows = []
    for threshold in np.arange(0.05, 0.96, 0.01):
        predicted = (probabilities >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append(
            {
                "threshold": float(round(threshold, 2)),
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }
        )
    return rows


def choose_threshold(rows: list[dict], target_recall: float, mode: str) -> tuple[float, str]:
    if mode == "recall":
        meeting = [row for row in rows if row["recall"] >= target_recall]
        if meeting:
            best = max(meeting, key=lambda row: (row["f1"], row["precision"]))
            return best["threshold"], "max_f1_subject_to_recall"
    best = max(rows, key=lambda row: (row["f1"], row["precision"]))
    return best["threshold"], "max_f1"


def metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    predicted = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / (tp + tn + fp + fn)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "support": {"benign": int(tn + fp), "malicious": int(fn + tp)},
    }


def baseline_predictions(matrix: np.ndarray) -> np.ndarray:
    index = {name: position for position, name in enumerate(FEATURE_NAMES)}
    return (
        (matrix[:, index["has_ip_address"]] == 1)
        | (matrix[:, index["suspicious_keywords_count"]] >= 1)
        | (matrix[:, index["count_hyphens"]] >= 3)
        | (matrix[:, index["is_shortened"]] == 1)
        | (matrix[:, index["count_at"]] >= 1)
    ).astype(int)


def train_random_forest(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray):
    model = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=1,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        class_weight="balanced_subsample",
    )
    started = time.perf_counter()
    model.fit(x_train, y_train)
    train_seconds = time.perf_counter() - started
    probabilities = model.predict_proba(x_val)[:, 1]
    return model, probabilities, train_seconds


def train_xgboost(x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray):
    model = XGBClassifier(
        n_estimators=600,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=1,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=RANDOM_STATE,
        early_stopping_rounds=50,
    )
    started = time.perf_counter()
    model.fit(x_train, y_train, eval_set=[(x_val, y_val)], verbose=False)
    train_seconds = time.perf_counter() - started
    probabilities = model.predict_proba(x_val)[:, 1]
    return model, probabilities, train_seconds


def shap_values(model: XGBClassifier, matrix: np.ndarray) -> tuple[np.ndarray, float]:
    booster = model.get_booster()
    contributions = booster.predict(DMatrix(matrix), pred_contribs=True)
    values = np.asarray(contributions[:, :-1], dtype=np.float64)
    base_value = float(contributions[0, -1])
    return values, base_value


def plot_confusion(matrix_values: dict, output: Path) -> None:
    tn, fp = matrix_values["tn"], matrix_values["fp"]
    fn, tp = matrix_values["fn"], matrix_values["tp"]
    grid = np.asarray([[tn, fp], [fn, tp]])
    figure, axis = plt.subplots(figsize=(5.6, 4.8))
    image = axis.imshow(grid, cmap="Purples")
    axis.set_xticks([0, 1], labels=["Prediksi benign", "Prediksi malicious"])
    axis.set_yticks([0, 1], labels=["Aktual benign", "Aktual malicious"])
    axis.set_title("Confusion Matrix — XGBoost")
    for row in range(2):
        for column in range(2):
            axis.text(
                column,
                row,
                f"{grid[row, column]:,}",
                ha="center",
                va="center",
                color="white" if grid[row, column] > grid.max() * 0.55 else "#1b1a2e",
                fontsize=14,
                fontweight="bold",
            )
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_feature_importance(values: list[dict], output: Path, title: str) -> None:
    ordered = sorted(values, key=lambda item: item["value"], reverse=True)[:12]
    labels = [item["feature"] for item in ordered][::-1]
    scores = [item["value"] for item in ordered][::-1]
    figure, axis = plt.subplots(figsize=(8.4, 5.2))
    axis.barh(labels, scores, color="#5b4de0")
    axis.set_title(title)
    axis.set_xlabel("Skor")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output, dpi=180)
    plt.close(figure)


def evaluate_test_cases(probabilities: dict[str, float], threshold: float) -> list[dict]:
    results = []
    for case in TEST_CASES:
        probability = float(probabilities[case["code"]])
        predicted = int(probability >= threshold)
        outcome = {
            (0, 0): "TN",
            (0, 1): "FP",
            (1, 1): "TP",
            (1, 0): "FN",
        }[(case["expected"], predicted)]
        results.append(
            {
                **case,
                "predicted": predicted,
                "probability": probability,
                "outcome": outcome,
            }
        )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Latih dan evaluasi model SentinelQR.")
    parser.add_argument("--target-recall", type=float, default=TARGET_RECALL)
    parser.add_argument("--threshold-mode", choices=["balanced", "recall"], default="balanced")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    args = parser.parse_args()

    np.random.seed(args.seed)
    train, test, dataset_stats = load_split()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    ASSET_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Train: {len(train):,} | Test: {len(test):,}")
    x_train_full, y_train_full = build_matrix(train)
    x_test, y_test = build_matrix(test)

    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=0.15,
        stratify=y_train_full,
        random_state=args.seed,
    )

    print("Melatih Random Forest...")
    rf_model, rf_val_probability, rf_train_seconds = train_random_forest(x_fit, y_fit, x_val, y_val)
    print("Melatih XGBoost...")
    xgb_model, xgb_val_probability, xgb_train_seconds = train_xgboost(x_fit, y_fit, x_val, y_val)

    thresholds = {}
    for name, probability in (("random_forest", rf_val_probability), ("xgboost", xgb_val_probability)):
        rows = threshold_table(y_val, probability)
        threshold, selection = choose_threshold(rows, args.target_recall, args.threshold_mode)
        thresholds[name] = {
            "threshold": threshold,
            "selection": selection,
            "validation": metrics(y_val, probability, threshold),
        }

    # Retrain both models on the full training split. Thresholds above are
    # selected on validation data and never on test.
    best_iteration = getattr(xgb_model, "best_iteration", None)
    xgb_estimators = (
        int(best_iteration) + 1
        if best_iteration is not None and int(best_iteration) > 0
        else 600
    )
    print(f"Retraining XGBoost pada seluruh train split ({xgb_estimators} trees)...")
    final_xgb = XGBClassifier(
        n_estimators=xgb_estimators,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=1,
        reg_lambda=1.0,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=args.seed,
    )
    started = time.perf_counter()
    final_xgb.fit(x_train_full, y_train_full, verbose=False)
    final_train_seconds = time.perf_counter() - started

    print("Retraining Random Forest pada seluruh train split...")
    final_rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        min_samples_leaf=1,
        n_jobs=-1,
        random_state=args.seed,
        class_weight="balanced_subsample",
    )
    started = time.perf_counter()
    final_rf.fit(x_train_full, y_train_full)
    final_rf_train_seconds = time.perf_counter() - started

    xgb_test_probability = final_xgb.predict_proba(x_test)[:, 1]
    rf_test_probability = final_rf.predict_proba(x_test)[:, 1]

    xgb_threshold = thresholds["xgboost"]["threshold"]
    rf_threshold = thresholds["random_forest"]["threshold"]
    xgb_test_metrics = metrics(y_test, xgb_test_probability, xgb_threshold)
    rf_test_metrics = metrics(y_test, rf_test_probability, rf_threshold)
    baseline_predicted = baseline_predictions(x_test)
    baseline_metrics = metrics(y_test, baseline_predicted.astype(float), 0.5)

    # Explain the main model on the test set.
    print("Menghitung TreeSHAP pada test set...")
    shap_started = time.perf_counter()
    test_shap, base_value = shap_values(final_xgb, x_test)
    shap_seconds = time.perf_counter() - shap_started

    margin = test_shap.sum(axis=1) + base_value
    margin_reference = final_xgb.predict(x_test, output_margin=True)
    additivity_error = float(np.max(np.abs(margin - margin_reference)))

    mean_abs_shap = np.mean(np.abs(test_shap), axis=0)
    booster_gain = final_xgb.get_booster().get_score(importance_type="gain")
    # NumPy training leaves XGBoost with f0..f14 names, so accept both forms.
    gain_values = [
        float(booster_gain.get(f"f{index}", booster_gain.get(name, 0.0)))
        for index, name in enumerate(FEATURE_NAMES)
    ]
    gain_total = sum(gain_values) or 1.0

    feature_importance = [
        {
            "feature": name,
            "gain": float(gain),
            "gain_normalized": float(gain / gain_total),
            "mean_abs_shap": float(value),
            "mean_abs_shap_normalized": float(value / (mean_abs_shap.sum() or 1.0)),
        }
        for name, gain, value in zip(FEATURE_NAMES, gain_values, mean_abs_shap)
    ]
    feature_importance.sort(key=lambda item: item["mean_abs_shap"], reverse=True)

    # Timing for the full inference path (feature extraction + model + SHAP).
    sample_count = min(200, len(x_test))
    per_sample_ms = []
    for index in range(sample_count):
        started = time.perf_counter()
        vector = np.asarray(
            [features_to_vector(extract_features(test["url"].iloc[index]))],
            dtype=np.float64,
        )
        _ = final_xgb.predict_proba(vector)[:, 1]
        _ = shap_values(final_xgb, vector)
        per_sample_ms.append((time.perf_counter() - started) * 1000)
    inference_seconds = float(np.mean(per_sample_ms))
    inference_p95 = float(np.percentile(per_sample_ms, 95))

    # Test cases (scan-url path, not image decode).
    test_case_probabilities = {}
    for case in TEST_CASES:
        vector = np.asarray([features_to_vector(extract_features(case["url"]))], dtype=np.float64)
        test_case_probabilities[case["code"]] = float(final_xgb.predict_proba(vector)[0, 1])
    test_cases = evaluate_test_cases(test_case_probabilities, xgb_threshold)

    model_meta = {
        "model_name": "XGBoost",
        "model_file": "sentinelqr_model.ubj",
        "feature_names": list(FEATURE_NAMES),
        "n_features": len(FEATURE_NAMES),
        "threshold": xgb_threshold,
        "threshold_selection": thresholds["xgboost"]["selection"],
        "target_recall": args.target_recall,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "xgboost_version": xgboost.__version__,
        "sklearn_version": sklearn.__version__,
        "hyperparameters": {
            "n_estimators": int(xgb_estimators),
            "max_depth": 6,
            "learning_rate": 0.08,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "min_child_weight": 1,
            "reg_lambda": 1.0,
            "tree_method": "hist",
        },
        "dataset": dataset_stats,
    }

    metrics_payload = {
        "dataset": dataset_stats,
        "main_model": "xgboost",
        "models": {
            "xgboost": {
                "validation": thresholds["xgboost"]["validation"],
                "test": xgb_test_metrics,
                "training_seconds": float(final_train_seconds),
                "threshold_selection": thresholds["xgboost"]["selection"],
            },
            "random_forest": {
                "validation": thresholds["random_forest"]["validation"],
                "test": rf_test_metrics,
                "training_seconds": float(final_rf_train_seconds),
                "threshold_selection": thresholds["random_forest"]["selection"],
            },
            "baseline_rule": {
                "test": baseline_metrics,
                "description": "IP mentah atau kata kunci sensitif atau >=3 hyphen atau shortener atau simbol @.",
            },
        },
        "feature_importance": feature_importance,
        "shap": {
            "method": "tree_shap_pred_contribs",
            "base_value_logit": base_value,
            "additivity_max_abs_error": additivity_error,
            "computed_seconds": float(shap_seconds),
        },
        "timing": {
            "inference_features_model_shap_ms_mean": float(inference_seconds),
            "inference_features_model_shap_ms_p95": inference_p95,
            "inference_sample_count": int(sample_count),
            "target_ms": 500,
        },
        "test_cases": test_cases,
    }

    final_xgb.save_model(MODEL_DIR / "sentinelqr_model.ubj")
    joblib.dump(final_rf, MODEL_DIR / "random_forest_model.joblib")
    with (MODEL_DIR / "model_meta.json").open("w", encoding="utf-8") as handle:
        json.dump(model_meta, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    with (ASSET_DIR / "metrics.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    plot_confusion(xgb_test_metrics["confusion_matrix"], ASSET_DIR / "confusion_matrix.png")
    plot_feature_importance(
        [{"feature": item["feature"], "value": item["mean_abs_shap"]} for item in feature_importance],
        ASSET_DIR / "feature_importance.png",
        "Feature Importance — mean |SHAP|",
    )
    plot_feature_importance(
        [{"feature": item["feature"], "value": item["gain"]} for item in feature_importance],
        ASSET_DIR / "feature_importance_gain.png",
        "Feature Importance — XGBoost gain",
    )

    print(json.dumps(metrics_payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
