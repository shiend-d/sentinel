"""Retrain Random Forest on the same full clean-data split as XGBoost.

Run:
    bash scripts/nix-python.sh -m scripts.train_rf_all_data
"""

from __future__ import annotations

import gc
import json
import shutil
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from app.config import METRICS_PATH, MODEL_DIR, ROOT
from ml.feature_extractor import extract_features, features_to_vector
from ml.train_model import choose_threshold, metrics, threshold_table

DATA_DIR = ROOT / "backend" / "data" / "processed"
RF_PATH = MODEL_DIR / "random_forest_model.joblib"
BACKUP_RF_PATH = MODEL_DIR / "backup_balanced" / "random_forest_model.joblib"
SEED = 42


def build_matrix(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(
        [features_to_vector(extract_features(url)) for url in frame["url"]],
        dtype=np.float64,
    )
    labels = frame["label"].to_numpy(dtype=np.int64)
    return matrix, labels


def main() -> None:
    pool = pd.read_csv(DATA_DIR / "clean_pool.csv", dtype={"url": str, "normalized_url": str, "label": int})
    test = pd.read_csv(DATA_DIR / "test.csv", dtype={"url": str, "normalized_url": str, "label": int})
    train_pool = pool[~pool["normalized_url"].isin(set(test["normalized_url"]))].reset_index(drop=True)

    print(f"train_pool={len(train_pool):,}")
    print("Mengekstrak fitur...")
    started = time.perf_counter()
    x_train, y_train = build_matrix(train_pool)
    x_test, y_test = build_matrix(test)
    print(f"Fitur selesai dalam {time.perf_counter() - started:.1f}s")

    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train,
        y_train,
        test_size=0.15,
        stratify=y_train,
        random_state=SEED,
    )

    print("Melatih RF pada all-data (validasi untuk threshold)...")
    started = time.perf_counter()
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=18,
        min_samples_leaf=5,
        max_features="sqrt",
        n_jobs=2,
        random_state=SEED,
        class_weight="balanced_subsample",
    )
    model.fit(x_fit, y_fit)
    validation_probability = model.predict_proba(x_val)[:, 1]
    rows = threshold_table(y_val, validation_probability)
    threshold, selection = choose_threshold(rows, 0.93, "balanced")
    validation = metrics(y_val, validation_probability, threshold)

    # Free the first model before training the final one; RF on 622k rows can
    # otherwise peak at several GB and trigger an OOM on an 11 GB laptop.
    del model, validation_probability, x_fit, x_val, y_fit, y_val
    gc.collect()

    print(f"Retraining RF pada seluruh all-data (threshold={threshold})...")
    started = time.perf_counter()
    final = RandomForestClassifier(
        n_estimators=150,
        max_depth=18,
        min_samples_leaf=5,
        max_features="sqrt",
        n_jobs=2,
        random_state=SEED,
        class_weight="balanced_subsample",
    )
    final.fit(x_train, y_train)
    training_seconds = time.perf_counter() - started

    probability = final.predict_proba(x_test)[:, 1]
    test_metrics = metrics(y_test, probability, threshold)

    # RF is evaluation-only; the app loads XGBoost. Keep the old model out of
    # the production path without writing a new multi-GB artifact.
    BACKUP_RF_PATH.parent.mkdir(parents=True, exist_ok=True)
    if RF_PATH.exists() and not BACKUP_RF_PATH.exists():
        shutil.move(RF_PATH, BACKUP_RF_PATH)

    payload = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    payload["models"]["random_forest"] = {
        "validation": validation,
        "test": test_metrics,
        "training_seconds": float(training_seconds),
        "threshold_selection": selection,
        "class_weight": "balanced_subsample",
        "note": "RF dievaluasi pada split all-data yang sama dengan XGBoost produksi.",
    }
    payload["models"]["baseline_rule"].pop("note", None)
    payload["models"]["baseline_rule"]["note"] = (
        "Baseline tidak memakai data latih; dievaluasi pada test set 8.000 yang sama."
    )
    payload["threshold_note"] = (
        "Model produksi: all clean data + scale_pos_weight, threshold 0.55 dipilih otomatis "
        "dari validation (F1 maksimum). RF juga dilatih pada all clean data."
    )
    METRICS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("threshold", threshold)
    print({k: round(test_metrics[k], 4) for k in ("accuracy", "precision", "recall", "f1")})


if __name__ == "__main__":
    main()
