"""Re-score the hand-crafted test cases without retraining the model.

Run after editing ml/test_cases.py:
    bash scripts/nix-python.sh -m scripts.reevaluate_test_cases
"""

from __future__ import annotations

import json

import numpy as np
from xgboost import XGBClassifier

from app.config import METRICS_PATH, MODEL_META_PATH, MODEL_PATH
from ml.feature_extractor import extract_features, features_to_vector
from ml.test_cases import TEST_CASES


def main() -> None:
    model = XGBClassifier()
    model.load_model(str(MODEL_PATH))
    meta = json.loads(MODEL_META_PATH.read_text(encoding="utf-8"))
    threshold = float(meta["threshold"])

    results = []
    for case in TEST_CASES:
        vector = np.asarray([features_to_vector(extract_features(case["url"]))], dtype=np.float64)
        probability = float(model.predict_proba(vector)[0, 1])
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
        print(f"{case['code']}: {outcome} ({probability:.3f})")

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    metrics["test_cases"] = results
    METRICS_PATH.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
