#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [ ! -x "$ROOT/backend/.venv/bin/uvicorn" ]; then
  echo "Backend environment belum siap." >&2
  echo "Jalankan:" >&2
  echo "  nix-shell -p python312 --run 'python3.12 -m venv backend/.venv'" >&2
  echo "  backend/.venv/bin/python -m pip install -r backend/requirements.txt" >&2
  exit 1
fi

cleanup() {
  if [ -n "${API_PID:-}" ]; then
    kill "$API_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

(
  exec "$ROOT/scripts/nix-python.sh" -m uvicorn app.main:app --reload --port 8000
) &
API_PID=$!

next dev
