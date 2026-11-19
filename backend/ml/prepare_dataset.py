"""Build the reproducible binary dataset for SentinelQR.

The source file is treated as raw input. Cleaning happens here, in code, so
the row counts in the report can be reproduced with one command.

Usage (from backend/):
    uv run python -m ml.prepare_dataset
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.feature_extractor import normalize_url

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RAW = ROOT / "dataset" / "malicious_phish_cleaned.csv"
DEFAULT_OUT = ROOT / "backend" / "data" / "processed"

LABEL_MAP = {
    "benign": 0,
    "phishing": 1,
    "defacement": 1,
    "malware": 1,
}
CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
WHITESPACE = re.compile(r"\s")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _int(value) -> int:
    return int(value)


def prepare(
    raw_path: Path = DEFAULT_RAW,
    out_dir: Path = DEFAULT_OUT,
    train_per_class: int = 100_000,
    test_per_class: int = 4_000,
    seed: int = 42,
    save_pool: Path | None = None,
) -> dict:
    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {raw_path}")

    stats: dict = {
        "input": {
            "path": str(raw_path),
            "sha256": sha256_file(raw_path),
        },
        "config": {
            "sample_per_class": train_per_class,
            "train_per_class": train_per_class,
            "test_per_class": test_per_class,
            "seed": seed,
            "label_map": LABEL_MAP,
        },
    }

    frame = pd.read_csv(raw_path, dtype=str, keep_default_na=False)
    frame.columns = [column.strip().lower() for column in frame.columns]
    if not {"url", "type"}.issubset(frame.columns):
        raise ValueError(f"Kolom wajib url,type tidak ditemukan: {list(frame.columns)}")

    frame["url"] = frame["url"].str.strip()
    frame["type"] = frame["type"].str.strip().str.lower()

    stats["raw"] = {
        "rows": _int(len(frame)),
        "label_counts": {str(key): _int(value) for key, value in frame["type"].value_counts().items()},
    }

    frame["label"] = frame["type"].map(LABEL_MAP)
    frame = frame[frame["label"].notna()].copy()
    frame["label"] = frame["label"].astype(int)
    stats["after_label_filter"] = {
        "rows": _int(len(frame)),
        "label_counts": {
            "benign": _int((frame["label"] == 0).sum()),
            "malicious": _int((frame["label"] == 1).sum()),
        },
        "source_type_counts": {str(key): _int(value) for key, value in frame["type"].value_counts().items()},
    }

    frame["normalized_url"] = frame["url"].map(normalize_url)
    valid = (
        frame["normalized_url"].str.len().ge(5)
        & ~frame["url"].str.contains(CONTROL_CHARS, regex=True)
        & ~frame["normalized_url"].str.contains(CONTROL_CHARS, regex=True)
        & ~frame["normalized_url"].str.contains(WHITESPACE, regex=True)
    )
    dropped_invalid = _int((~valid).sum())
    frame = frame[valid].copy()
    stats["after_invalid_filter"] = {
        "rows": _int(len(frame)),
        "dropped_invalid": dropped_invalid,
        "label_counts": {
            "benign": _int((frame["label"] == 0).sum()),
            "malicious": _int((frame["label"] == 1).sum()),
        },
    }

    grouped = frame.groupby("normalized_url", sort=False)["label"].agg(["nunique", "count"])
    conflict_urls = grouped[grouped["nunique"] > 1].index
    conflict_rows = _int(frame["normalized_url"].isin(conflict_urls).sum())

    conflict_examples = []
    for url in list(conflict_urls)[:20]:
        rows = frame[frame["normalized_url"] == url][["url", "type", "label"]]
        conflict_examples.append(
            {
                "normalized_url": url,
                "rows": [
                    {"url": row.url, "type": row.type, "label": _int(row.label)}
                    for row in rows.itertuples(index=False)
                ],
            }
        )

    without_conflicts = frame[~frame["normalized_url"].isin(conflict_urls)].copy()
    before_dedup = len(without_conflicts)
    clean = without_conflicts.drop_duplicates(subset="normalized_url", keep="first")
    duplicate_rows_removed = _int(before_dedup - len(clean))

    stats["after_conflict_and_dedup"] = {
        "rows": _int(len(clean)),
        "conflict_groups": _int(len(conflict_urls)),
        "conflict_rows_dropped": conflict_rows,
        "duplicate_rows_collapsed": duplicate_rows_removed,
        "label_counts": {
            "benign": _int((clean["label"] == 0).sum()),
            "malicious": _int((clean["label"] == 1).sum()),
        },
        "conflict_examples": conflict_examples,
    }

    benign_pool = clean[clean["label"] == 0]
    malicious_pool = clean[clean["label"] == 1]

    # Hold out a fixed, stratified test set first so the train split can grow
    # without leaking into the evaluation set.
    test_benign = benign_pool.sample(n=min(test_per_class, len(benign_pool)), random_state=seed)
    test_malicious = malicious_pool.sample(n=min(test_per_class, len(malicious_pool)), random_state=seed)
    test = (
        pd.concat([test_benign, test_malicious])
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )

    train_benign_pool = benign_pool.drop(test_benign.index)
    train_malicious_pool = malicious_pool.drop(test_malicious.index)
    train_benign = train_benign_pool.sample(
        n=min(train_per_class, len(train_benign_pool)), random_state=seed
    )
    train_malicious = train_malicious_pool.sample(
        n=min(train_per_class, len(train_malicious_pool)), random_state=seed
    )
    train = (
        pd.concat([train_benign, train_malicious])
        .sample(frac=1.0, random_state=seed)
        .reset_index(drop=True)
    )

    stats["sample"] = {
        "rows": _int(len(train) + len(test)),
        "label_counts": {
            "benign": _int((train["label"] == 0).sum() + (test["label"] == 0).sum()),
            "malicious": _int((train["label"] == 1).sum() + (test["label"] == 1).sum()),
        },
    }

    overlap = set(train["normalized_url"]) & set(test["normalized_url"])
    if overlap:
        raise RuntimeError(f"Kebocoran data: {len(overlap)} URL muncul di train dan test.")

    columns = ["url", "normalized_url", "label"]
    out_dir.mkdir(parents=True, exist_ok=True)
    train[columns].to_csv(out_dir / "train.csv", index=False)
    test[columns].to_csv(out_dir / "test.csv", index=False)

    stats["split"] = {
        "train_rows": _int(len(train)),
        "test_rows": _int(len(test)),
        "train_label_counts": {
            "benign": _int((train["label"] == 0).sum()),
            "malicious": _int((train["label"] == 1).sum()),
        },
        "test_label_counts": {
            "benign": _int((test["label"] == 0).sum()),
            "malicious": _int((test["label"] == 1).sum()),
        },
        "normalized_url_overlap": len(overlap),
    }
    stats["output"] = {
        "train": str(out_dir / "train.csv"),
        "test": str(out_dir / "test.csv"),
    }

    if save_pool is not None:
        save_pool.parent.mkdir(parents=True, exist_ok=True)
        clean[["url", "normalized_url", "label", "type"]].to_csv(save_pool, index=False)
        stats["output"]["clean_pool"] = str(save_pool)

    with (out_dir / "stats.json").open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Bersihkan dataset dan buat split train/test.")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--train-per-class", type=int, default=100_000)
    parser.add_argument("--test-per-class", type=int, default=4_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-pool", action="store_true")
    args = parser.parse_args()

    stats = prepare(
        raw_path=args.raw,
        out_dir=args.out,
        train_per_class=args.train_per_class,
        test_per_class=args.test_per_class,
        seed=args.seed,
        save_pool=(args.out / "clean_pool.csv") if args.save_pool else None,
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
