# SentinelQR — Project Handoff & Agent Notes

Last updated: 2026-11-18  
Repo: `/home/shiend/Documents/SCHOOL/Semester_5/KI/UAS/capstone-ki`  
Branch: `main`

Dokumen ini merangkum kondisi proyek, keputusan, angka terakhir, dan hal-hal yang mudah salah. Baca ini dulu sebelum melanjutkan pekerjaan. PRD final ada di `PRD.md` (v3.0). `temp/` berisi PRD lama dan referensi Figma Make; `temp/` di-ignore oleh git.

## 1. Tujuan dan ruang lingkup

Final Project **Keamanan Informasi (KP70065004)**, Topik 1 **Defensive AI**.

Produk: **SentinelQR** — deteksi URL berbahaya di balik kode QR.

Klasifikasi biner:

- `0` = **benign** (aman)
- `1` = **malicious** (gabungan `phishing` + `defacement` + `malware`)

Ruang lingkup:

- Input gambar QR (upload/webcam) atau URL langsung.
- Deteksi/decode QR + bounding box dengan OpenCV.
- 15 fitur leksikal + XGBoost.
- Penjelasan per prediksi dengan TreeSHAP.
- Evaluasi: precision, recall, F1, confusion matrix, FP/FN.

Di luar ruang lingkup:

- Membuka/mengunjungi URL target.
- Crawling atau headless browser.
- QR non-web (Wi-Fi, vCard, QRIS, dsb).
- Deployment produksi / aplikasi mobile native.

## 2. Stack dan arsitektur

- **Frontend:** Next.js 16.4.6 (App Router, Turbopack), React 19, Tailwind CSS 4.
- **Backend:** FastAPI + Uvicorn, Python 3.12 (venv NixOS).
- **ML:** XGBoost, scikit-learn, NumPy, pandas, TreeSHAP (`pred_contribs`).
- **CV:** OpenCV (`opencv-python-headless`).
- **QR sample:** `qrcode[pil]`.

Alur:

```text
Browser (localhost:3000)
  └─ /api/*  ── Next rewrite ──>  FastAPI (127.0.0.1:8000)
                                   ├─ OpenCV decode + anotasi
                                   ├─ normalize + 15 fitur
                                   ├─ XGBoost predict_proba
                                   ├─ threshold 0.55
                                   └─ TreeSHAP per scan
```

Model produksi hanya **satu**: XGBoost (`backend/models/sentinelqr_model.ubj`). Baseline rule hanya untuk evaluasi. Random Forest sudah dihapus dari UI dan artefaknya; metriknya masih ada di `metrics.json` bila diperlukan untuk laporan.

## 3. Dataset dan pipeline cleaning

Sumber: `dataset/malicious_phish_cleaned.csv` (tidak di-commit; `/dataset/` di-ignore).

Isi file sumber:

- 641.125 baris, kolom `url,type`, UTF-8.
- `benign` 428.080; `defacement` 95.308; `phishing` 94.092; `malware` 23.645.
- Masih ada 4 kelas; belum biner.
- SHA-256: `268b423a5abf1d1e16c62b5f1e9dd0e233097fe3f2bc1d074b49d747393eb58b`

Pipeline `backend/ml/prepare_dataset.py`:

1. Filter ke `benign` + semua malicious (`phishing/defacement/malware`).
2. Normalisasi: lowercase, buang `http://`, `https://`, `www.`.
3. Buang baris invalid/terlalu pendek/karakter kontrol.
4. Dedup **setelah normalisasi**.
5. Buang seluruh grup URL yang punya label benign dan malicious sekaligus.
6. Split test hold-out tetap 4.000 benign + 4.000 malicious.
7. Ambil train dari sisa pool.

Angka pipeline terakhir (`backend/data/processed/stats.json`):

- Setelah filter label: **641.125** (422.964 benign + 207.791 malicious sebelum invalid).
- Setelah invalid: **640.801** (324 dibuang).
- Setelah dedup + buang konflik: **630.755** (422.964 benign + 207.791 malicious).
- Konflik label dibuang: **4.050 grup / 8.238 baris**.
- Duplikat yang diciutkan: **1.808 baris**.
- Test: **8.000** (4.000 benign + 4.000 malicious).
- Train all-data: **622.755** (418.964 benign + 203.791 malicious).
- Overlap train/test: **0**.
- Seed: **42**.

Catatan penting:

- File “cleaned” dari rekan masih 4 kelas dan masih punya 6 duplikat exact/konflik. Cleaning sebenarnya dilakukan oleh kode, bukan manual.
- Angka di PRD awal (428.103/94.111) sedikit berbeda dari file aktual (428.080/94.092); gunakan angka aktual untuk laporan.
- Jangan dedup sebelum normalisasi; `http://x`, `https://x`, dan `www.x` akan lolos sebagai duplikat dan bocor ke test.
- `backend/data/` di-ignore; `clean_pool.csv` ±78 MB, `train.csv`, `test.csv`, `stats.json`.

Perintah:

```bash
npm run dataset:prepare
# atau dengan clean pool untuk eksperimen:
bash scripts/nix-python.sh -m ml.prepare_dataset --save-pool
```

## 4. Model, threshold, dan explainability

Model produksi: **XGBoost all clean data + `scale_pos_weight`**.

- Train: 622.755 baris.
- `scale_pos_weight`: **2,0559** (418.964 benign / 203.791 malicious).
- Hyperparameter: `n_estimators=800`, `max_depth=6`, `learning_rate=0.08`, `subsample=0.9`, `colsample_bytree=0.9`, `tree_method="hist"`, early stopping 50.
- Threshold: **0,55**.
- Threshold dipilih otomatis dari validation: sweep 0,05–0,95, kriteria **F1 maksimum** (`--threshold-mode balanced`). Bukan input manual.
- Model disimpan sebagai `.ubj` (bukan pickle), meta di `backend/models/model_meta.json`.

Metrik test (8.000 baris, threshold 0.55):

| Metrik | Nilai |
|---|---:|
| Accuracy | 83,56% |
| Precision | 87,16% |
| Recall | 78,73% |
| F1 | 82,73% |
| ROC-AUC | 92,85% |
| Confusion matrix | TN 3.536 · FP 464 · FN 851 · TP 3.149 |
| Inference mean | ~6,6 ms (fitur+model+SHAP) |

Target yang dipakai di UI sekarang (mode presisi): F1 ≥82%, recall ≥78%, precision ≥85%, inference <500 ms. Target awal PRD 92%/93% berlaku untuk model phishing-only dan tidak tercapai pada scope all-malicious.

Baseline rule (bukan model, hanya if-else IP/keyword/hyphen/shortener/`@`):

- Precision 47,56%; recall 28,55%; F1 **35,68%**.
- Tidak memakai data latih; dievaluasi pada test 8.000 yang sama.

Random Forest:

- Pernah dilatih pada all-data: threshold 0,52, precision 87,77%, recall 79,63%, F1 83,50%, accuracy 84,26%.
- **Dihapus dari UI dan tidak dipakai aplikasi** karena berat (training 400 pohon sempat OOM ~6 GB) dan tidak wajib di tugas.
- Artefak 2 GB sudah dihapus. Metrik masih ada di `metrics.json` jika ingin disebut di laporan sebagai eksperimen opsional.
- Script opsional: `backend/scripts/train_rf_all_data.py` (150 pohon, `max_depth=18`, `n_jobs=2`, ±0,9 GB).

Explainability:

- Per scan: `booster.predict(DMatrix(vector), pred_contribs=True)`.
- Kontribusi dalam **log-odds**: positif mendorong berbahaya, negatif menahan.
- `logit = base_value + Σ SHAP`; probabilitas = sigmoid(logit).
- Grafik “Kontribusi fitur” di Langkah 3 = SHAP **lokal** untuk satu URL.
- Grafik “Feature importance” di Evaluasi = mean |SHAP| **global** pada test set, bukan bobot manual.
- AI explanation di UI dibuat dari fitur dengan kontribusi positif/negatif terbesar, bukan aturan if-else classifier.

15 fitur (manual feature engineering):

1. `url_length`
2. `hostname_length`
3. `path_length`
4. `count_dots`
5. `count_hyphens`
6. `count_at`
7. `count_question`
8. `count_percent`
9. `count_equal`
10. `count_digits`
11. `count_subdirs`
12. `has_ip_address`
13. `is_shortened`
14. `suspicious_keywords_count`
15. `shannon_entropy`

Fitur ditentukan manual; XGBoost hanya belajar cara memakainya (split pohon, ambang, leaf score). Daftar keyword dan shortener juga manual. Tidak ada bobot linear manual per fitur.

## 5. API FastAPI

File: `backend/app/main.py`, service: `backend/app/services/predictor.py`, `backend/app/services/qr.py`.

Endpoint:

- `GET /api/health` — status model, nama model, feature count, threshold.
- `GET /api/metrics` — isi `backend/assets/metrics.json`.
- `GET /api/model` — metadata model.
- `POST /api/scan` — multipart `file`; decode QR + prediksi + anotasi.
- `POST /api/scan-url` — JSON `{ "url": "..." }`; prediksi tanpa gambar.
- `GET /api/docs` — Swagger.
- `/api/experiments` sudah dihapus (dulu untuk perbandingan 200k).

Perilaku:

- Model dimuat saat startup. **Setelah training/ganti model, restart backend** agar threshold/model baru terpakai.
- Upload maksimal 10 MB; format PNG/JPEG/WEBP; maksimal 25 MP.
- Gambar diproses di memori, tidak disimpan.
- Hanya URL web (`http/https` atau domain) yang dianalisis; QR non-web ditolak 422.
- Tidak ada request keluar ke URL target.
- Error konsisten: `{ "error": { "code": "...", "message": "..." } }`.
- CORS diizinkan untuk localhost/127.0.0.1; normalnya frontend memakai Next rewrite sehingga satu origin.

## 6. Frontend Next.js

Root Next app (bukan folder `frontend/`):

- `app/page.tsx` → `app/components/App.tsx`
- `app/components/Scanner.tsx` — Langkah 1–3, upload/webcam/URL langsung, sampel TC-01–TC-08.
- `app/components/Evaluation.tsx` — metrik, confusion matrix, feature importance, kasus tepi, ringkasan dataset.
- `app/components/Logs.tsx` — riwayat sesi + ekspor CSV dengan netralisasi formula injection.
- `app/components/Icon.tsx` — ikon SVG.
- `lib/api.ts`, `lib/types.ts`, `lib/testCases.ts`.

Fitur UI:

- Tab: Pemindai QR, Evaluasi model, Riwayat.
- Input URL langsung memakai `POST /api/scan-url`.
- Sampel QR ada di `public/test_qr/` (TC-01..TC-08).
- Kartu sampel menampilkan **Label asli**, bukan prediksi. Setelah scan muncul **Evaluasi sampel: TN/FP/TP/FN**.
- Langkah 2 menampilkan: URL, vonis, skor risiko, threshold 0,55, alasan, model XGBoost, total/decode, target <500 ms.
- Langkah 3 menampilkan alasan risiko, catatan konteks, kontribusi fitur (log-odds), dan vektor 15 fitur.
- URL panjang harus wrap (`break-all`); grid memakai `minmax(0, 1fr)` dan `overflow-hidden`.
- Tidak ada pill “Model siap” di header.
- Tidak ada kartu “Analisis statis” di sidebar.
- Logo: ikon perisai ungu + teks **SentinelQR**; subtitle “URL threat detector” dihapus.
- Tidak ada pembahasan 200k/balanced di UI.

Next config:

- `next.config.ts` punya rewrite `/api/:path*` → `http://127.0.0.1:8000/api/:path*`.
- Tailwind via `@tailwindcss/turbopack`.
- `tsconfig.json` exclude `temp`.

## 7. Perintah dan setup NixOS

Prasyarat:

- Node.js 22+.
- Python 3.12. Jangan pakai Python sistem 3.14 untuk wheel XGBoost/OpenCV.
- `uv` tersedia; NixOS.

Setup awal:

```bash
npm install
nix-shell -p python312 --run 'python3.12 -m venv backend/.venv'
uv pip install --python backend/.venv/bin/python -r backend/requirements.txt
uv pip install --python backend/.venv/bin/python --no-deps -r backend/requirements-xgboost.txt
```

Kenapa `--no-deps` untuk XGBoost:

- XGBoost 3.4.1 menarik `nvidia-nccl-cu13` di Linux. Itu hanya untuk GPU dan membuat instalasi sangat lambat/besar. CPU tidak membutuhkannya.

Runner Python lintas-OS:

- `scripts/run-python.mjs` memilih interpreter:
  - NixOS (`/nix/store` ada): delegasi ke `scripts/nix-python.sh`.
  - Windows: `backend/.venv/Scripts/python.exe`.
  - macOS/Linux non-NixOS: `backend/.venv/bin/python`.
- `scripts/nix-python.sh` menambahkan `libstdc++`, `libgomp`, `libgcc_s`, `glib`, dan `zlib` 64-bit dari `/nix/store` ke `LD_LIBRARY_PATH`, lalu exec Python.
- Semua perintah Python backend lewat `scripts/run-python.mjs` (sudah dipakai `package.json`).
- `scripts/dev.mjs` menyalakan backend + frontend dan mematikan keduanya saat keluar; `scripts/dev.sh` kini hanya memanggil Node runner ini.
- Jangan pilih library 32-bit; wrapper NixOS memfilter `x86-64`.

Windows (lokal):

```bat
py -3.12 -m venv backend\.venv
backend\.venv\Scripts\python -m pip install -r backend\requirements.txt
backend\.venv\Scripts\python -m pip install --no-deps -r backend\requirements-xgboost.txt
npm install
npm run dev
```

- Dataset tidak diperlukan untuk menjalankan aplikasi; hanya untuk `npm run train`.
- Webcam hanya berjalan di `localhost`/HTTPS, bukan `http://IP-LAN`.

Perintah npm:

```bash
npm run dev          # backend 8000 + Next 3000 (scripts/dev.mjs, lintas-OS)
npm run dev:web      # Next saja
npm run dev:api      # backend saja
npm run dataset:prepare
npm run train        # prepare --save-pool + XGBoost all-data + promote
npm run generate:qr  # regenerate public/test_qr
npm run test:api     # pytest backend
npm run lint
npm run build
```

Catatan:

- `npm run train` sekarang menjalankan: `prepare_dataset --save-pool` → `scripts.train_all_data` → `scripts.promote_all_data`. Jadi model produksi all-data (622.755 train) direproduksi, threshold dipilih otomatis (F1 maksimum), lalu model dipromosikan.
- `ml/train_model.py` adalah trainer **balanced 200k** (eksperimen lama). Jangan jalankan langsung tanpa sadar: ia akan menimpa model produksi dengan model balanced 200k. Gunakan hanya jika memang ingin kembali ke mode balanced.
- `scripts.train_rf_all_data.py` adalah eksperimen RF opsional dan berat; tidak dipanggil oleh `npm run train` dan tidak dipakai aplikasi.
- `npm run train` menimpa `sentinelqr_model.ubj`, `model_meta.json`, `metrics.json`, `test_cases`, dan grafik.
- Setelah training, restart backend (`npm run dev:api`) agar model baru termuat.
- `scripts/dev.mjs` menyalakan backend + frontend dan mematikan keduanya saat keluar; `scripts/dev.sh` hanya wrapper Unix untuk runner Node ini.
- Di Windows, `desktop.ini` di-ignore; `.venv` harus dibuat ulang di Windows (tidak portabel dari NixOS).

Artefak penting:

- `backend/models/sentinelqr_model.ubj` — model produksi (all-data).
- `backend/models/model_meta.json` — threshold, feature names, versi.
- `backend/assets/metrics.json` — metrik, test cases, feature importance, timing.
- `backend/assets/confusion_matrix.png`, `feature_importance*.png` — untuk laporan.
- `backend/models/backup_balanced/` — backup model balanced 200k.
- `backend/assets/experiments/` — metrik eksperimen lama.
- `backend/data/processed/` — train/test/clean pool/stats (ignored).

## 8. Testing dan status verifikasi

Terakhir diverifikasi:

- `npm run test:api` → **16 passed**.
- `npx tsc --noEmit` → bersih.
- `npm run lint` → bersih.
- `npm run build` → sukses.
- `GET /api/health` → model all-data, threshold **0,55**.
- `POST /api/scan-url` dan `POST /api/scan` berfungsi.
- QR sample di `public/test_qr/` terlayani HTTP 200.

Hasil test case aktual (model all-data, threshold 0,55):

- TC-01 `bacaanringan.com` → TN 38,8%
- TC-02 `perpustakaankota.org` → TN 52,8%
- TC-03 IP + dana/verifikasi → TP 99,9%
- TC-04 typosquat/query → TP 75,9%
- TC-05 shortener → FP 82,6%
- TC-06 cloud `sso-akademik-cloud.com` → TP 68,2%
- TC-07 malware download → TP 90,7%
- TC-08 download di domain kecil → FP 58,7%

## 9. Hal yang mudah salah / perlu dilanjutkan

1. **PRD final ada di `PRD.md` (v3.0).** PRD lama di `temp/` sudah outdated (Streamlit, threshold 50%, phishing-only, 40k sample, target 92/93%). Gunakan `PRD.md` untuk laporan; angka di sana sudah disinkronkan dengan model all-data dan threshold 0,55.
2. **Feature engineering vs learning.** 15 fitur dan daftar keyword/shortener ditentukan manual; XGBoost belajar cara memakainya. Jangan klaim fitur “ditemukan otomatis”.
3. **Threshold bukan input manual.** Threshold dipilih otomatis dari validation (F1 maksimum); angka 0,55 berasal dari proses itu.
4. **Jangan dedup sebelum normalisasi.** Bisa menyebabkan leakage `http/https/www`.
5. **Label noise.** Dataset punya defacement/malware yang tampak seperti domain normal; FP/FN harus dianalisis di laporan.
6. **Random Forest opsional.** Tidak wajib di tugas; jika dihidupkan lagi, gunakan konfigurasi hemat memori dan jangan simpan model 2 GB.
7. **Baseline bukan model.** If-else, hanya pembanding; tidak dipakai scan.
8. **`metrics.json` adalah sumber evaluasi.** Kalau mengubah test case atau threshold, jalankan ulang training/reevaluasi; jangan edit angka manual.
9. **Model dimuat saat startup.** Ganti model → restart backend.
10. **Commit artefak?** `backend/models/` dan `backend/assets/` belum tentu di-commit; putuskan apakah model kecil + metrics ikut repo. Dataset dan `backend/data/` jangan di-commit.
11. **README mungkin belum sinkron** dengan penghapusan RF/200k; `AGENTS.md` ini lebih akurat.
12. **Tugas tidak mewajibkan perbandingan model.** Fokus keamanan: XGBoost + FP/FN + SHAP + edge cases.

## 10. Peta file

```text
app/
  components/App.tsx        Dashboard + sidebar + tabs
  components/Scanner.tsx    Step 1-3, upload/webcam/URL, samples
  components/Evaluation.tsx Metrics, confusion matrix, importance, edge cases, dataset
  components/Logs.tsx       Session logs + CSV export
  components/Icon.tsx       SVG icons
lib/
  api.ts                    fetch client
  types.ts                  API/metrics types
  testCases.ts              TC-01..TC-08 metadata
backend/
  app/main.py               FastAPI routes
  app/config.py             paths, limits, CORS
  app/schemas.py            Pydantic response models
  app/services/qr.py        OpenCV decode + annotate
  app/services/predictor.py XGBoost + SHAP + reasons
  ml/feature_extractor.py   15 features (manual)
  ml/prepare_dataset.py     cleaning + train/test split
  ml/train_model.py         XGBoost training, threshold, RF/baseline, metrics
  ml/test_cases.py          TC-01..TC-08
  scripts/generate_test_qr.py
  scripts/reevaluate_test_cases.py
  scripts/train_all_data.py (eksperimen, opsional)
  scripts/train_rf_all_data.py (RF all-data, opsional/berat)
  scripts/promote_all_data.py (promosi model all-data)
  scripts/set_balanced_threshold.py (eksperimen threshold lama)
  tests/                    pytest (16 tests)
  models/                   model.ubj + meta + backup
  assets/                   metrics.json + plots + experiments
public/test_qr/             QR TC-01..TC-08 + manifest
scripts/
  dev.sh                    backend + Next
  nix-python.sh             wrapper LD_LIBRARY_PATH NixOS
dataset/                    sumber (ignored)
temp/                       PRD + Figma ref (ignored)
```

<!-- BEGIN:nextjs-agent-rules -->

## This is NOT the Next.js you know

This version has breaking changes — APIs, conventions, and file structure may all differ from your training data. Read the relevant guide in `node_modules/next/dist/docs/` (resolved from this file's directory; in monorepos the `next` package may not be visible from the repo root) before writing any code. Heed deprecation notices.

This block is written and re-added by `next dev` — verify at `node_modules/next/dist/server/lib/generate-agent-files.js`. Removing it from a diff only re-creates the uncommitted change; committing it with your work keeps the tree clean.

<!-- END:nextjs-agent-rules -->
