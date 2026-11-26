# SentinelQR

Deteksi URL berbahaya di balik kode QR menggunakan Computer Vision, 15 fitur leksikal URL, XGBoost, dan penjelasan TreeSHAP.

Proyek ini dibuat untuk Final Project mata kuliah **Keamanan Informasi (KP70065004)**, Program Studi Informatika, Universitas Siliwangi.

## Ruang lingkup

- Input: gambar QR (unggah berkas atau tangkapan webcam).
- Decoding QR dan bounding box: OpenCV di backend.
- Klasifikasi biner: **benign vs malicious** (phishing + defacement + malware).
- Model utama: XGBoost; pembanding: Random Forest; baseline: aturan leksikal sederhana.
- Explainability: TreeSHAP per prediksi (`pred_contribs`), plus feature importance global.
- Aplikasi tidak pernah membuka atau menghubungi URL yang diuji.

## Arsitektur

```text
Next.js 16 (port 3000)
  └─ /api/*  ──rewrite──>  FastAPI (port 8000)
                              ├─ OpenCV: deteksi/decode QR + anotasi
                              ├─ 15 fitur leksikal
                              ├─ XGBoost: probabilitas malicious
                              └─ TreeSHAP: kontribusi tiap fitur
```

Model dan metrik dihasilkan oleh pipeline training di `backend/`:

```text
dataset/malicious_phish_cleaned.csv
  → filter label → normalisasi → dedup → buang konflik label/noise
  → sample seimbang 20k + 20k → split 80/20 (seed 42)
  → Random Forest vs XGBoost → threshold tuning di validation
  → model.ubj + metrics.json + confusion matrix + feature importance
```

## Prasyarat

- Node.js 22+ dan npm.
- Python 3.12. Di NixOS gunakan Python 3.12 dari Nix; di Windows gunakan `py -3.12`.
- Dataset `dataset/malicious_phish_cleaned.csv` (tidak di-commit ke git). Dataset hanya diperlukan untuk training ulang; menjalankan aplikasi cukup memakai model dan metrik yang sudah ada.

## Setup

**NixOS:**

```bash
npm install
nix-shell -p python312 --run 'python3.12 -m venv backend/.venv'
uv pip install --python backend/.venv/bin/python -r backend/requirements.txt
uv pip install --python backend/.venv/bin/python --no-deps -r backend/requirements-xgboost.txt
```

> Catatan NixOS: `scripts/nix-python.sh` menambahkan `libstdc++`, `libgomp`, `glib`, dan `zlib`
> dari store Nix ke `LD_LIBRARY_PATH` sebelum menjalankan Python. Ini dibutuhkan agar wheel
> numpy/OpenCV/XGBoost bisa dimuat. Instalasi XGBoost memakai `--no-deps` supaya tidak
> mengunduh `nvidia-nccl-cu13` yang hanya untuk GPU.

**Windows (PowerShell/CMD):**

```bat
npm install
py -3.12 -m venv backend\.venv
backend\.venv\Scripts\python -m pip install -r backend\requirements.txt
backend\.venv\Scripts\python -m pip install --no-deps -r backend\requirements-xgboost.txt
```

**macOS/Linux non-NixOS:**

```bash
npm install
python3.12 -m venv backend/.venv
backend/.venv/bin/python -m pip install -r backend/requirements.txt
backend/.venv/bin/python -m pip install --no-deps -r backend/requirements-xgboost.txt
```

`scripts/run-python.mjs` otomatis memilih venv Python yang benar: wrapper NixOS di NixOS, `.venv/Scripts/python.exe` di Windows, atau `.venv/bin/python` di Unix.

Untuk **menjalankan aplikasi**, dataset tidak perlu ada. Untuk **training ulang**, letakkan dataset di `dataset/malicious_phish_cleaned.csv` lalu jalankan:

```bash
npm run train          # prepare --save-pool + XGBoost all-data + promote
npm run generate:qr    # buat 8 gambar QR uji di public/test_qr
```

`npm run train` menghasilkan:

- `backend/data/processed/clean_pool.csv`, `train.csv`, `test.csv`, `stats.json`
- `backend/models/sentinelqr_model.ubj`, `model_meta.json`
- `backend/assets/metrics.json`, `confusion_matrix.png`, `feature_importance*.png`

## Menjalankan aplikasi

```bash
npm run dev
```

Perintah ini menjalankan FastAPI di `http://127.0.0.1:8000` dan Next.js di `http://localhost:3000`.

`npm run dev` memakai `scripts/dev.mjs`, jadi berjalan di Windows, macOS, dan Linux. Di Windows pastikan `backend\.venv` sudah dibuat; `scripts/run-python.mjs` otomatis memakai `backend\.venv\Scripts\python.exe`.

Terpisah:

```bash
npm run dev:api   # FastAPI saja
npm run dev:web   # Next.js saja
```

Dokumentasi API tersedia di `http://127.0.0.1:8000/api/docs`. Next.js mem-proxy `/api/*` ke backend, jadi frontend tetap satu origin dan tidak membutuhkan CORS untuk pemakaian normal.

## Pengujian

```bash
npm run test:api
npm run lint
npm run build
```

## Struktur proyek

```text
app/                     UI Next.js (App Router, client components)
  components/            Dashboard, Scanner, Evaluation, Logs, Icon
lib/                     Tipe API, client fetch, metadata test case
backend/
  app/                   FastAPI: config, schemas, services (QR, predictor)
  ml/                    Feature extractor, cleaning, training, test cases
  scripts/               Generator QR uji
  tests/                 Unit test fitur dan API
  models/                Artefak model (dihasilkan training)
  assets/                metrics.json dan grafik evaluasi
scripts/dev.sh           Menjalankan backend + frontend bersama
dataset/                 Dataset sumber (di-ignore)
temp/ref/                Referensi desain Figma Make (bukan kode runtime)
```

## Keamanan dan etika

- Tidak ada HTTP request ke URL target; analisis murni leksikal.
- Gambar diproses di memori dan tidak disimpan ke disk.
- Batas unggahan 10 MB, validasi format dan dimensi gambar, serta validasi payload QR agar hanya URL web yang dianalisis.
- Ekspor CSV menetralkan formula injection (`=`, `+`, `-`, `@`) karena URL berasal dari input yang tidak dipercaya.
- QR berbahaya pada `public/test_qr` hanya untuk demonstrasi lab lokal.

## Keterbatasan

- Detektor berbasis fitur leksikal; tidak memeriksa konten halaman, sertifikat, atau reputasi domain.
- `defacement` dan `malware` disertakan dalam kelas malicious, tetapi sinyal leksikalnya lebih lemah daripada phishing. Hasil per kelas dibahas di laporan.
- Split dataset bersifat acak setelah deduplikasi; evaluasi pada distribusi dunia nyata yang tidak seimbang akan berbeda.
- Aplikasi dijalankan lokal; deployment publik di luar ruang lingkup.
