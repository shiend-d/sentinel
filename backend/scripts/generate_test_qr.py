"""Generate the QR samples used by the demo and the test-case report.

Usage (from backend/):
    uv run python -m scripts.generate_test_qr
"""

from __future__ import annotations

import json
from pathlib import Path

import qrcode

from ml.test_cases import TEST_CASES

ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "public" / "test_qr"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for case in TEST_CASES:
        qr = qrcode.QRCode(
            version=None,
            error_correction=qrcode.constants.ERROR_CORRECT_M,
            box_size=10,
            border=4,
        )
        qr.add_data(case["url"])
        qr.make(fit=True)
        image = qr.make_image(fill_color="black", back_color="white")
        target = OUTPUT_DIR / case["file"]
        image.save(target)
        manifest.append(
            {
                "code": case["code"],
                "file": case["file"],
                "url": case["url"],
                "expected": case["expected"],
                "purpose": case["purpose"],
            }
        )
        print(f"{case['code']}: {target}")

    with (OUTPUT_DIR / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
