"""Experiment: train XGBoost on ALL clean rows with class weighting.

This does not touch the production model. It writes to models/experiments and
assets/experiments so the result can be compared with the balanced-200k model.

Run (after `bash scripts/nix-python.sh -m ml.prepare_dataset --save-pool`):
    bash scripts/nix-python.sh -m scripts.train_all_data
"""

from __future__ import annotations

import json
import platform
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from app.config import ASSET_DIR, METRICS_PATH, MODEL_DIR, ROOT
from ml.feature_extractor import FEATURE_NAMES, extract_features, features_to_vector
from ml.test_cases import TEST_CASES
from ml.train_model import choose_threshold, metrics, threshold_table

DATA_DIR = ROOT / "backend" / "data" / "processed"
EXPERIMENT_MODEL_DIR = MODEL_DIR / "experiments"
EXPERIMENT_ASSET_DIR = ASSET_DIR / "experiments"
THRESHOLD_MODE = "balanced"
TARGET_RECALL = 0.93
SEED = 42


def build_matrix(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(
        [features_to_vector(extract_features(url)) for url in frame["url"]],
        dtype=np.float64,
    )
    labels = frame["label"].to_numpy(dtype=np.int64)
    return matrix, labels


def main() -> None:
    pool_path = DATA_DIR / "clean_pool.csv"
    test_path = DATA_DIR / "test.csv"
    if not pool_path.exists():
        raise FileNotFoundError(
            "clean_pool.csv belum ada. Jalankan: "
            "bash scripts/nix-python.sh -m ml.prepare_dataset --save-pool"
        )

    pool = pd.read_csv(pool_path, dtype={"url": str, "normalized_url": str, "label": int})
    test = pd.read_csv(test_path, dtype={"url": str, "normalized_url": str, "label": int})

    test_urls = set(test["normalized_url"])
    train_pool = pool[~pool["normalized_url"].isin(test_urls)].reset_index(drop=True)

    benign = int((train_pool["label"] == 0).sum())
    malicious = int((train_pool["label"] == 1).sum())
    scale_pos_weight = benign / malicious
    print(f"train_pool={len(train_pool):,} benign={benign:,} malicious={malicious:,}")
    print(f"scale_pos_weight={scale_pos_weight:.4f}")

    print("Mengekstrak fitur train pool...")
    started = time.perf_counter()
    x_train_full, y_train_full = build_matrix(train_pool)
    x_test, y_test = build_matrix(test)
    feature_seconds = time.perf_counter() - started
    print(f"Fitur selesai dalam {feature_seconds:.1f}s")

    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train_full,
        y_train_full,
        test_size=0.15,
        stratify=y_train_full,
        random_state=SEED,
    )

    print("Melatih XGBoost all-data dengan scale_pos_weight...")
    started = time.perf_counter()
    model = XGBClassifier(
        n_estimators=800,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=1,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=SEED,
        early_stopping_rounds=50,
    )
    model.fit(x_fit, y_fit, eval_set=[(x_val, y_val)], verbose=False)
    train_seconds = time.perf_counter() - started

    rows = threshold_table(y_val, model.predict_proba(x_val)[:, 1])
    threshold, selection = choose_threshold(rows, TARGET_RECALL, THRESHOLD_MODE)
    validation = metrics(y_val, model.predict_proba(x_val)[:, 1], threshold)

    best_iteration = getattr(model, "best_iteration", None)
    n_estimators = int(best_iteration) + 1 if best_iteration is not None and int(best_iteration) > 0 else 800
    print(f"Retraining all-data ({n_estimators} trees, threshold={threshold})...")
    started = time.perf_counter()
    final = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=6,
        learning_rate=0.08,
        subsample=0.9,
        colsample_bytree=0.9,
        min_child_weight=1,
        reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=SEED,
    )
    final.fit(x_train_full, y_train_full, verbose=False)
    final_train_seconds = time.perf_counter() - started

    probability = final.predict_proba(x_test)[:, 1]
    test_metrics = metrics(y_test, probability, threshold)

    test_cases = []
    for case in TEST_CASES:
        vector = np.asarray(
            [features_to_vector(extract_features(case["url"]))],
            dtype=np.float64,
        )
        p = float(final.predict_proba(vector)[0, 1])
        predicted = int(p >= threshold)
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
                "probability": p,
                "outcome": outcome,
            }
        )

    EXPERIMENT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EXPERIMENT_ASSET_DIR.mkdir(parents=True, exist_ok=True)
    final.save_model(EXPERIMENT_MODEL_DIR / "xgb_all_data.ubj")

    current = json.loads(METRICS_PATH.read_text(encoding="utf-8"))["models"]["xgboost"]["test"]
    payload = {
        "experiment": "all_clean_data_with_scale_pos_weight",
        "dataset": {
            "clean_pool_rows": int(len(pool)),
            "test_rows": int(len(test)),
            "train_pool_rows": int(len(train_pool)),
            "train_benign": benign,
            "train_malicious": malicious,
            "scale_pos_weight": float(scale_pos_weight),
        },
        "model": {
            "name": "XGBoost (all clean data + scale_pos_weight)",
            "threshold": float(threshold),
            "threshold_selection": selection,
            "n_estimators": int(n_estimators),
            "feature_seconds": float(feature_seconds),
            "training_seconds": float(final_train_seconds),
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "xgboost_version": xgboost.__version__,
            "sklearn_version": sklearn.__version__,
            "feature_names": list(FEATURE_NAMES),
        },
        "validation": validation,
        "test": test_metrics,
        "balanced_200k_reference": current,
        "test_cases": test_cases,
    }
    (EXPERIMENT_ASSET_DIR / "all_data_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (EXPERIMENT_MODEL_DIR / "all_data_meta.json").write_text(
        json.dumps(payload["model"], indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\n=== ALL DATA ===")
    print({k: round(test_metrics[k], 4) for k in ("accuracy", "precision", "recall", "f1")})
    print("=== BALANCED 200K REFERENCE ===")
    print({k: round(current[k], 4) for k in ("accuracy", "precision", "recall", "f1")})
    for case in test_cases:
        print(case["code"], case["outcome"], round(case["probability"], 3))


if __name__ == "__main__":
    main()
