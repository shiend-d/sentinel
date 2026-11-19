#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT/backend"

is_x64() {
  file -L "$1" 2>/dev/null | grep -q "x86-64"
}

# NixOS does not put generic gcc/glibc libs on LD_LIBRARY_PATH, so manylinux
# wheels (numpy, cv2, xgboost) fail to import. Resolve the store paths and add
# them before exec'ing the project venv Python.
GCC_LIB=""
for package in /nix/store/*-gcc-*-lib; do
  if [ -f "$package/lib/libstdc++.so.6" ] && [ -f "$package/lib/libgomp.so.1" ] && is_x64 "$package/lib/libstdc++.so.6"; then
    GCC_LIB="$package/lib"
    break
  fi
done

GCCG_LIB=""
for package in /nix/store/*-gcc-*-libgcc; do
  if [ -f "$package/lib/libgcc_s.so.1" ] && is_x64 "$package/lib/libgcc_s.so.1"; then
    GCCG_LIB="$package/lib"
    break
  fi
done

GLIB_LIB=""
for package in /nix/store/*-glib-*/lib; do
  if [ -f "$package/libglib-2.0.so.0" ] && is_x64 "$package/libglib-2.0.so.0"; then
    GLIB_LIB="$package"
    break
  fi
done

ZLIB_LIB=""
for package in /nix/store/*-zlib-*/lib; do
  if [ -f "$package/libz.so.1" ] && is_x64 "$package/libz.so.1"; then
    ZLIB_LIB="$package"
    break
  fi
done

for required in "$GCC_LIB" "$GCCG_LIB" "$GLIB_LIB" "$ZLIB_LIB"; do
  if [ -z "$required" ]; then
    echo "Library C/C++ NixOS tidak ditemukan. Pasang gcc, glib, dan zlib via konfigurasi Nix." >&2
    exit 1
  fi
done

export LD_LIBRARY_PATH="$GCC_LIB:$GCCG_LIB:$GLIB_LIB:$ZLIB_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
exec .venv/bin/python "$@"
