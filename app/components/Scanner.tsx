"use client";
/* eslint-disable @next/next/no-img-element */

import { useCallback, useEffect, useRef, useState } from "react";
import Icon, { type IconName } from "./Icon";
import { ApiError, scanImage, scanUrl } from "@/lib/api";
import { TEST_CASES } from "@/lib/testCases";
import type { FeatureVector, LogEntry, ScanResponse } from "@/lib/types";

type Status = "idle" | "processing" | "done" | "noqr" | "error";
type Mode = "upload" | "webcam";

const FEATURE_KEYS: (keyof FeatureVector)[] = [
  "url_length",
  "hostname_length",
  "path_length",
  "count_dots",
  "count_hyphens",
  "count_at",
  "count_question",
  "count_percent",
  "count_equal",
  "count_digits",
  "count_subdirs",
  "has_ip_address",
  "is_shortened",
  "suspicious_keywords_count",
  "shannon_entropy",
];

const FEATURE_INFO: Record<keyof FeatureVector, string> = {
  url_length: "Panjang total URL setelah normalisasi",
  hostname_length: "Panjang bagian domain (hostname)",
  path_length: "Panjang path setelah domain",
  count_dots: 'Jumlah titik "."',
  count_hyphens: 'Jumlah tanda hubung "-"',
  count_at: 'Jumlah simbol "@"',
  count_question: 'Jumlah tanda tanya "?"',
  count_percent: 'Jumlah karakter encoding "%"',
  count_equal: 'Jumlah tanda sama dengan "="',
  count_digits: "Total karakter angka 0-9",
  count_subdirs: 'Jumlah garis miring "/" pada path',
  has_ip_address: "Domain berupa alamat IP mentah",
  is_shortened: "Memakai layanan penyingkat tautan",
  suspicious_keywords_count: "Kata umpan (login, dana, download, dst.)",
  shannon_entropy: "Keacakan karakter (bit per karakter)",
};

const pct = (value: number) => `${(value * 100).toFixed(1)}%`;
const ms = (value: number) => `${Math.max(1, Math.round(value))} ms`;

function sampleOutcome(expected: 0 | 1, predicted: 0 | 1): "TN" | "FP" | "TP" | "FN" {
  if (expected === 0) return predicted === 0 ? "TN" : "FP";
  return predicted === 1 ? "TP" : "FN";
}

function formatFeature(value: number): string {
  return Number.isInteger(value) ? String(value) : value.toFixed(3);
}

function toneClass(tone: "danger" | "warn" | "ok"): string {
  if (tone === "danger") return "bg-risk-soft text-risk";
  if (tone === "warn") return "bg-warn-soft text-warn";
  return "bg-safe-soft text-safe";
}

export default function Scanner({
  onScan,
  active,
}: {
  onScan: (entry: Omit<LogEntry, "id" | "time">) => void;
  active: boolean;
}) {
  const [mode, setMode] = useState<Mode>("upload");
  const [status, setStatus] = useState<Status>("idle");
  const [preview, setPreview] = useState<string | null>(null);
  const [fileName, setFileName] = useState("");
  const [result, setResult] = useState<ScanResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [drag, setDrag] = useState(false);
  const [activeTc, setActiveTc] = useState<string | null>(null);
  const [activeExpected, setActiveExpected] = useState<0 | 1 | null>(null);
  const [urlInput, setUrlInput] = useState("");
  const [camError, setCamError] = useState("");
  const [copied, setCopied] = useState(false);
  const [showVec, setShowVec] = useState(false);

  const fileRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const objectUrlRef = useRef<string | null>(null);
  const requestIdRef = useRef(0);

  const replacePreviewWithBlob = useCallback((blob: Blob) => {
    if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    const url = URL.createObjectURL(blob);
    objectUrlRef.current = url;
    setPreview(url);
  }, []);

  const replacePreviewWithData = useCallback((data: string) => {
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    setPreview(data);
  }, []);

  const stopCam = useCallback(() => {
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
  }, []);

  useEffect(() => {
    return () => {
      stopCam();
      if (objectUrlRef.current) URL.revokeObjectURL(objectUrlRef.current);
    };
  }, [stopCam]);

  useEffect(() => {
    if (!active || mode !== "webcam") {
      stopCam();
      return;
    }
    const media = navigator.mediaDevices;
    if (!media?.getUserMedia) {
      queueMicrotask(() =>
        setCamError("Peramban ini tidak mendukung akses kamera. Gunakan opsi unggah berkas."),
      );
      return;
    }

    let cancelled = false;
    media
      .getUserMedia({ video: { facingMode: "environment" } })
      .then((stream) => {
        if (cancelled) {
          stream.getTracks().forEach((track) => track.stop());
          return;
        }
        streamRef.current = stream;
        if (videoRef.current) videoRef.current.srcObject = stream;
      })
      .catch(() => {
        if (!cancelled) {
          setCamError("Kamera tidak dapat diakses. Periksa izin peramban atau gunakan unggah berkas.");
        }
      });

    return () => {
      cancelled = true;
      stopCam();
    };
  }, [active, mode, stopCam]);

  const processBlob = useCallback(
    async (blob: Blob, filename: string, source: string) => {
      const requestId = ++requestIdRef.current;
      setStatus("processing");
      setResult(null);
      setError(null);
      setShowVec(false);
      replacePreviewWithBlob(blob);

      try {
        const response = await scanImage(blob, filename);
        if (requestId !== requestIdRef.current) return;
        setResult(response);
        if (response.annotated_image_b64) {
          replacePreviewWithData(
            `data:${response.image_mime ?? "image/png"};base64,${response.annotated_image_b64}`,
          );
        }
        setStatus("done");
        onScan({
          source,
          url: response.url,
          verdict: response.verdict,
          risk: response.probability,
        });
      } catch (err) {
        if (requestId !== requestIdRef.current) return;
        const apiError =
          err instanceof ApiError
            ? err
            : new ApiError(
                0,
                "NETWORK_ERROR",
                "Tidak dapat menghubungi backend. Pastikan FastAPI berjalan di port 8000.",
              );
        setError(apiError.message);
        setStatus(apiError.code === "QR_NOT_FOUND" ? "noqr" : "error");
      }
    },
    [onScan, replacePreviewWithBlob, replacePreviewWithData],
  );

  const handleFile = useCallback(
    (file?: File | null) => {
      if (!file) return;
      setActiveTc(null);
      setActiveExpected(null);
      setFileName(file.name);
      if (!/^image\/(png|jpe?g|webp)$/i.test(file.type)) {
        if (objectUrlRef.current) {
          URL.revokeObjectURL(objectUrlRef.current);
          objectUrlRef.current = null;
        }
        setResult(null);
        setPreview(null);
        setError("Format berkas harus PNG, JPG, JPEG, atau WEBP.");
        setStatus("error");
        return;
      }
      void processBlob(file, file.name, file.name);
    },
    [processBlob],
  );

  const runSample = useCallback(
    async (code: string) => {
      const testCase = TEST_CASES.find((item) => item.code === code);
      if (!testCase) return;
      setActiveTc(code);
      setActiveExpected(testCase.expected);
      setFileName(testCase.file);
      setError(null);
      try {
        const response = await fetch(`/test_qr/${testCase.file}`);
        if (!response.ok) throw new Error("Gambar sampel tidak ditemukan.");
        const blob = await response.blob();
        await processBlob(blob, testCase.file, `${testCase.code} · ${testCase.file}`);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Gagal memuat gambar sampel.");
        setStatus("error");
      }
    },
    [processBlob],
  );

  const capture = useCallback(() => {
    const video = videoRef.current;
    if (!video || !video.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext("2d");
    if (!context) return;
    context.drawImage(video, 0, 0);
    canvas.toBlob((blob) => {
      if (!blob) return;
      setFileName("webcam_capture.png");
      setActiveTc(null);
      setActiveExpected(null);
      void processBlob(blob, "webcam_capture.png", "webcam");
    }, "image/png");
  }, [processBlob]);

  const analyzeUrl = useCallback(async () => {
    const value = urlInput.trim();
    if (!value) return;

    const requestId = ++requestIdRef.current;
    if (objectUrlRef.current) {
      URL.revokeObjectURL(objectUrlRef.current);
      objectUrlRef.current = null;
    }
    setPreview(null);
    setFileName("URL manual");
    setActiveTc(null);
    setActiveExpected(null);
    setStatus("processing");
    setResult(null);
    setError(null);
    setShowVec(false);

    try {
      const response = await scanUrl(value);
      if (requestId !== requestIdRef.current) return;
      setResult(response);
      setStatus("done");
      onScan({
        source: "URL manual",
        url: response.url,
        verdict: response.verdict,
        risk: response.probability,
      });
    } catch (err) {
      if (requestId !== requestIdRef.current) return;
      const apiError =
        err instanceof ApiError
          ? err
          : new ApiError(
              0,
              "NETWORK_ERROR",
              "Tidak dapat menghubungi backend. Pastikan FastAPI berjalan di port 8000.",
            );
      setError(apiError.message);
      setStatus("error");
    }
  }, [onScan, urlInput]);

  const copyUrl = useCallback(async () => {
    if (!result) return;
    await navigator.clipboard?.writeText(result.url);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1400);
  }, [result]);

  const bad = result?.verdict === "BERBAHAYA";
  const predictedLabel = result ? (result.verdict === "BERBAHAYA" ? 1 : 0) : null;
  const activeSampleOutcome =
    result && activeExpected !== null && predictedLabel !== null
      ? sampleOutcome(activeExpected, predictedLabel)
      : null;
  const rankedContributions = result
    ? [...result.explanation.contributions]
        .sort((a, b) => Math.abs(b.shap) - Math.abs(a.shap))
        .filter((item) => item.share > 0.02)
        .slice(0, 6)
    : [];
  const maxContribution = Math.max(1, ...rankedContributions.map((item) => Math.abs(item.shap)));
  const riskPercent = result ? result.probability * 100 : 0;
  const thresholdPercent = result ? result.threshold * 100 : 50;

  return (
    <div className="space-y-5">
      <div className="grid gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)]">
        <section className="card min-w-0 p-5 rise">
          <header className="flex flex-wrap items-center justify-between gap-3">
            <div>
              <p className="text-[11px] font-semibold tracking-[0.14em] text-muted uppercase">Langkah 1</p>
              <h2 className="text-[17px] font-semibold">Input gambar QR atau URL</h2>
            </div>
            <div className="flex rounded-full bg-canvas p-1 text-[13px] font-medium">
              {(["upload", "webcam"] as const).map((item) => (
                <button
                  key={item}
                  onClick={() => {
                    setMode(item);
                    setCamError("");
                  }}
                  className={`flex items-center gap-1.5 rounded-full px-3.5 py-1.5 transition ${
                    mode === item ? "bg-white text-brand shadow-sm" : "text-muted hover:text-ink"
                  }`}
                >
                  <Icon name={item === "upload" ? "upload" : "camera"} size={14} />
                  {item === "upload" ? "Unggah" : "Webcam"}
                </button>
              ))}
            </div>
          </header>

          <div className="mt-4">
            {mode === "upload" ? (
              <div
                onDragOver={(event) => {
                  event.preventDefault();
                  setDrag(true);
                }}
                onDragLeave={() => setDrag(false)}
                onDrop={(event) => {
                  event.preventDefault();
                  setDrag(false);
                  handleFile(event.dataTransfer.files[0]);
                }}
                className={`relative flex min-h-[300px] items-center justify-center overflow-hidden rounded-2xl border-[1.5px] border-dashed transition ${
                  drag ? "border-brand bg-brand-soft" : "border-[#d9d7ea] bg-[#fafaff]"
                }`}
              >
                {preview ? (
                  <>
                    <img
                      src={preview}
                      alt="Pratinjau QR dengan bounding box"
                      className="max-h-[360px] w-full object-contain p-3"
                    />
                    {status === "processing" && (
                      <div className="sweep absolute inset-x-6 h-0.5 bg-brand shadow-[0_0_14px_3px_rgba(91,77,224,0.5)]" />
                    )}
                  </>
                ) : (
                  <div className="px-6 text-center">
                    <div className="mx-auto grid size-12 place-items-center rounded-2xl bg-brand-soft text-brand">
                      <Icon name="image" size={22} />
                    </div>
                    <p className="mt-3 text-[15px] font-semibold">Tarik gambar QR ke sini</p>
                    <p className="mt-1 text-[13px] text-muted">Format .png, .jpg, .jpeg, .webp</p>
                    <button
                      onClick={() => fileRef.current?.click()}
                      className="mt-4 rounded-full bg-brand px-5 py-2 text-[13px] font-semibold text-white transition hover:bg-brand-deep"
                    >
                      Pilih berkas
                    </button>
                  </div>
                )}
                <input
                  ref={fileRef}
                  type="file"
                  accept=".png,.jpg,.jpeg,.webp"
                  hidden
                  onChange={(event) => {
                    handleFile(event.target.files?.[0]);
                    event.target.value = "";
                  }}
                />
              </div>
            ) : (
              <div className="relative overflow-hidden rounded-2xl bg-ink">
                {camError ? (
                  <div className="grid min-h-[300px] place-items-center p-8 text-center text-[13px] text-white/70">
                    {camError}
                  </div>
                ) : (
                  <>
                    <video ref={videoRef} autoPlay playsInline muted className="aspect-[4/3] w-full object-cover" />
                    <div className="pointer-events-none absolute inset-[18%] rounded-2xl border-2 border-white/60" />
                    <button
                      onClick={capture}
                      className="absolute bottom-4 left-1/2 flex -translate-x-1/2 items-center gap-2 rounded-full bg-white px-5 py-2.5 text-[13px] font-semibold text-ink shadow-lg"
                    >
                      <Icon name="camera" size={16} /> Ambil gambar
                    </button>
                  </>
                )}
              </div>
            )}
          </div>

          <div className="mt-3 flex items-center justify-between text-[12px] text-muted">
            <span className="truncate">
              {fileName
                ? fileName === "URL manual"
                  ? "Sumber: URL manual"
                  : `Berkas: ${fileName}`
                : "Belum ada gambar dipilih"}
            </span>
            {preview && mode === "upload" && (
              <button onClick={() => fileRef.current?.click()} className="font-semibold text-brand hover:underline">
                Ganti gambar
              </button>
            )}
          </div>

          <form
            onSubmit={(event) => {
              event.preventDefault();
              void analyzeUrl();
            }}
            className="mt-3 flex items-center gap-2"
          >
            <div className="flex min-w-0 flex-1 items-center gap-2 rounded-xl border border-line bg-[#fafaff] px-3 py-2 focus-within:border-brand">
              <Icon name="link" size={14} className="shrink-0 text-muted" />
              <input
                value={urlInput}
                onChange={(event) => setUrlInput(event.target.value)}
                placeholder="Atau tempel URL langsung di sini..."
                inputMode="url"
                autoComplete="off"
                spellCheck={false}
                className="min-w-0 flex-1 bg-transparent font-mono text-[12px] text-ink outline-none placeholder:text-muted"
              />
            </div>
            <button
              type="submit"
              disabled={!urlInput.trim() || status === "processing"}
              className="shrink-0 rounded-xl bg-ink px-4 py-2 text-[12.5px] font-semibold text-white transition hover:bg-black disabled:opacity-40"
            >
              Analisis
            </button>
          </form>
          <p className="mt-1.5 text-[11px] text-muted">
            Tanpa QR: URL hanya dianalisis sebagai teks dan tidak dibuka.
          </p>

          {status === "noqr" && error && (
            <div className="mt-3 flex gap-3 rounded-xl bg-warn-soft p-3.5 text-[13px] text-[#8a560c]">
              <Icon name="alert" className="mt-0.5 shrink-0" />
              <p>
                <b>Kode QR tidak ditemukan.</b> {error}
              </p>
            </div>
          )}

          {status === "error" && error && (
            <div className="mt-3 flex gap-3 rounded-xl bg-risk-soft p-3.5 text-[13px] text-risk">
              <Icon name="alert" className="mt-0.5 shrink-0" />
              <p>{error}</p>
            </div>
          )}
        </section>

        <section className="card flex min-w-0 flex-col overflow-hidden p-5 rise" style={{ animationDelay: "60ms" }}>
          <p className="text-[11px] font-semibold tracking-[0.14em] text-muted uppercase">Langkah 2</p>
          <h2 className="text-[17px] font-semibold">Hasil deteksi dan vonis AI</h2>

          {!result ? (
            <Pipeline processing={status === "processing"} />
          ) : (
            <div className="mt-4 flex min-w-0 flex-1 flex-col gap-4">
              <div>
                <p className="mb-1.5 text-[12px] font-medium text-muted">Tautan tersembunyi di balik QR</p>
                <div className="flex w-full min-w-0 max-w-full items-start gap-2 overflow-hidden rounded-xl border border-line bg-[#fafaff] py-2 pr-2 pl-3.5">
                  <Icon name="link" size={15} className="mt-0.5 shrink-0 text-muted" />
                  <code className="min-w-0 max-w-full flex-1 font-mono text-[13px] break-all select-all">
                    {result.url}
                  </code>
                  <button
                    onClick={() => void copyUrl()}
                    className="shrink-0 rounded-lg px-2.5 py-1.5 text-[12px] font-semibold text-brand hover:bg-brand-soft"
                  >
                    {copied ? "Tersalin" : "Salin"}
                  </button>
                </div>
                <p className="mt-1.5 flex items-center gap-1.5 text-[11.5px] text-muted">
                  <Icon name="lock" size={12} /> Hanya teks. Tautan tidak dibuka dan tidak ada permintaan jaringan ke tujuan.
                </p>
                <p className="mt-1 font-mono text-[11px] break-all text-muted">
                  normalized: {result.normalized_url}
                </p>
                {Boolean(result.qr_count && result.qr_count > 1) && (
                  <p className="mt-1 text-[11.5px] text-warn">
                    Terdeteksi {result.qr_count} kode QR; yang dianalisis adalah kode pertama.
                  </p>
                )}
              </div>

              {activeSampleOutcome && activeExpected !== null && (
                <div
                  className={`flex items-start gap-3 rounded-xl p-3.5 text-[12.5px] ${
                    activeSampleOutcome === "TP" || activeSampleOutcome === "TN"
                      ? "bg-safe-soft text-safe"
                      : "bg-warn-soft text-[#8a560c]"
                  }`}
                >
                  <Icon
                    name={activeSampleOutcome === "TP" || activeSampleOutcome === "TN" ? "check" : "alert"}
                    size={16}
                    className="mt-0.5 shrink-0"
                  />
                  <div>
                    <p className="font-semibold">Evaluasi sampel: {activeSampleOutcome}</p>
                    <p className="mt-0.5 leading-relaxed">
                      Label asli kartu adalah <b>{activeExpected === 0 ? "Aman" : "Berbahaya"}</b>, sedangkan
                      prediksi model{" "}
                      <b>{result.verdict === "BERBAHAYA" ? "Berbahaya" : "Tidak terindikasi"}</b>.{" "}
                      {activeSampleOutcome === "FP" &&
                        "Ini contoh False Positive: model terlalu agresif pada sampel ini."}
                      {activeSampleOutcome === "FN" &&
                        "Ini contoh False Negative: model melewatkan sampel berbahaya."}
                      {activeSampleOutcome === "TP" && "Model benar mendeteksi sampel berbahaya."}
                      {activeSampleOutcome === "TN" && "Model benar menyatakan sampel aman."}
                    </p>
                  </div>
                </div>
              )}

              <div className={`relative overflow-hidden rounded-2xl p-5 ${bad ? "bg-risk-soft" : "bg-safe-soft"}`}>
                <div className="flex items-center gap-4">
                  <div
                    className={`grid size-14 shrink-0 place-items-center rounded-2xl text-white ${
                      bad ? "bg-risk" : "bg-safe"
                    }`}
                  >
                    <Icon name={bad ? "alert" : "check"} size={28} />
                  </div>
                  <div className="min-w-0">
                    <p className={`text-[11px] font-semibold tracking-[0.14em] uppercase ${bad ? "text-risk" : "text-safe"}`}>
                      Vonis model
                    </p>
                    <p className={`text-[26px] leading-tight font-bold ${bad ? "text-risk" : "text-safe"}`}>
                      {result.verdict}
                    </p>
                    <p className="text-[13px] text-ink/70">
                      {bad
                        ? "Terindikasi berbahaya berdasarkan pola URL. Jangan buka tautan ini."
                        : "Tidak terindikasi berbahaya berdasarkan pola URL. Tetap berhati-hati."}
                    </p>
                  </div>
                </div>
                <div className="mt-5">
                  <div className="mb-1.5 flex items-baseline justify-between text-[12px]">
                    <span className="font-medium text-ink/70">Skor risiko</span>
                    <span className={`text-[20px] font-bold tabular-nums ${bad ? "text-risk" : "text-safe"}`}>
                      {pct(result.probability)}
                    </span>
                  </div>
                  <div className="relative h-2.5 rounded-full bg-white/80">
                    <div
                      className={`h-full rounded-full transition-all duration-700 ${bad ? "bg-risk" : "bg-safe"}`}
                      style={{ width: `${Math.max(2, riskPercent)}%` }}
                    />
                    <div
                      className="absolute -top-1 bottom-[-4px] w-px bg-ink/40"
                      style={{ left: `${Math.min(99, Math.max(1, thresholdPercent))}%` }}
                    />
                  </div>
                  <div className="mt-1 flex justify-between text-[10.5px] text-ink/50">
                    <span>0%</span>
                    <span>ambang {pct(result.threshold)}</span>
                    <span>100%</span>
                  </div>
                  <p className="mt-1 text-[10.5px] text-ink/50">
                    Ambang dipilih otomatis dari validation (F1 maksimum).
                  </p>
                </div>
              </div>

              <dl className="grid grid-cols-2 gap-3 text-[12px] sm:grid-cols-4">
                {[
                  ["Model", "XGBoost"],
                  ["Total", ms(result.timing_ms.total)],
                  ["Decode", ms(result.timing_ms.decode)],
                  ["Target", "< 500 ms"],
                ].map(([key, value]) => (
                  <div key={key} className="rounded-xl bg-canvas px-3 py-2.5">
                    <dt className="text-muted">{key}</dt>
                    <dd className="mt-0.5 text-[14px] font-semibold">{value}</dd>
                  </div>
                ))}
              </dl>
            </div>
          )}
        </section>
      </div>

      <section className="card p-5 rise" style={{ animationDelay: "120ms" }}>
        <p className="text-[11px] font-semibold tracking-[0.14em] text-muted uppercase">Langkah 3</p>
        <h2 className="text-[17px] font-semibold">Rincian analisis fitur leksikal</h2>

        {!result ? (
          <p className="mt-3 rounded-xl bg-canvas px-4 py-5 text-[13px] text-muted">
            Alasan risiko dan vektor 15 fitur akan muncul di sini setelah sebuah QR dipindai.
          </p>
        ) : (
          <div className="mt-4 grid gap-6 lg:grid-cols-2">
            <div>
              <ul className="space-y-2.5">
                {result.explanation.top_reasons.map((reason, index) => (
                  <li key={`${reason.feature ?? "reason"}-${index}`} className="flex gap-3 text-[13.5px] leading-snug">
                    <span
                      className={`mt-0.5 grid size-5 shrink-0 place-items-center rounded-full ${toneClass(reason.tone)}`}
                    >
                      <Icon name={reason.tone === "ok" ? "check" : "alert"} size={12} />
                    </span>
                    {reason.text}
                  </li>
                ))}
              </ul>
              {result.context.notes.length > 0 && (
                <div className="mt-4 rounded-xl bg-canvas p-3.5">
                  <p className="text-[11px] font-semibold tracking-[0.12em] text-muted uppercase">Catatan konteks</p>
                  <ul className="mt-1.5 space-y-1 text-[12px] leading-relaxed text-ink/70">
                    {result.context.notes.map((note) => (
                      <li key={note}>• {note}</li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
            <div>
              <p className="mb-2.5 text-[12px] font-medium text-muted">Kontribusi fitur terhadap skor risiko (log-odds)</p>
              <div className="space-y-2">
                {rankedContributions.map((item) => (
                  <div key={item.feature} className="grid grid-cols-[150px_1fr_44px] items-center gap-3 text-[12px]">
                    <span className="truncate font-mono text-[11.5px]">{item.feature}</span>
                    <div className="h-2 rounded-full bg-canvas">
                      <div
                        className={`h-full rounded-full ${item.shap > 0 ? "bg-risk" : "bg-safe"}`}
                        style={{ width: `${Math.max(2, (Math.abs(item.shap) / maxContribution) * 100)}%` }}
                      />
                    </div>
                    <span className={`text-right tabular-nums ${item.shap > 0 ? "text-risk" : "text-safe"}`}>
                      {item.shap > 0 ? "+" : ""}
                      {item.shap.toFixed(2)}
                    </span>
                  </div>
                ))}
                {rankedContributions.length === 0 && (
                  <p className="text-[13px] text-muted">Tidak ada fitur yang menaikkan skor secara berarti.</p>
                )}
              </div>
              <p className="mt-3 text-[11px] leading-snug text-muted">{result.explanation.note}</p>
            </div>
          </div>
        )}

        {result && (
          <div className="mt-5 border-t border-line pt-4">
            <button
              onClick={() => setShowVec((value) => !value)}
              className="flex items-center gap-2 text-[13px] font-semibold text-brand"
            >
              <Icon name="chevron" size={16} className={`transition ${showVec ? "rotate-180" : ""}`} />
              Lihat vektor 15 fitur numerik
            </button>
            {showVec && (
              <div className="mt-3 overflow-hidden rounded-xl border border-line">
                <div className="grid sm:grid-cols-2 sm:divide-x divide-line">
                  {[FEATURE_KEYS.slice(0, 8), FEATURE_KEYS.slice(8)].map((column, columnIndex) => (
                    <table key={columnIndex} className="w-full text-[12.5px]">
                      <tbody className="divide-y divide-line">
                        {column.map((key) => (
                          <tr key={key}>
                            <td className="px-4 py-2">
                              <span className="font-mono text-[12px]">{key}</span>
                              <span className="block text-[11px] text-muted">{FEATURE_INFO[key]}</span>
                            </td>
                            <td className="px-4 py-2 text-right font-mono font-medium tabular-nums">
                              {formatFeature(result.features[key])}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  ))}
                </div>
              </div>
            )}
          </div>
        )}
      </section>

      <section className="card p-5 rise" style={{ animationDelay: "180ms" }}>
        <div className="flex flex-wrap items-end justify-between gap-2">
          <div>
            <h2 className="text-[17px] font-semibold">Sampel uji TC-01 sampai TC-08</h2>
            <p className="text-[13px] text-muted">
              QR dibuat dari payload skenario pengujian. Badge di kartu adalah label asli, bukan prediksi
              model. Klik untuk melihat hasil nyata.
            </p>
          </div>
          <span className="rounded-full bg-warn-soft px-3 py-1 text-[11.5px] font-medium text-[#8a560c]">
            Khusus lab lokal, tidak untuk disebarkan
          </span>
        </div>
        <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4 xl:grid-cols-4">
          {TEST_CASES.map((testCase) => (
            <button
              key={testCase.code}
              onClick={() => void runSample(testCase.code)}
              className={`group rounded-2xl border p-3 text-left transition hover:-translate-y-0.5 hover:shadow-md ${
                activeTc === testCase.code ? "border-brand bg-brand-soft/50" : "border-line bg-white"
              }`}
            >
              <div className="aspect-square overflow-hidden rounded-lg bg-white ring-1 ring-line">
                <img src={`/test_qr/${testCase.file}`} alt={testCase.file} className="size-full object-contain" />
              </div>
              <div className="mt-2.5 flex items-center justify-between gap-2">
                <span className="text-[13px] font-semibold">{testCase.code}</span>
                <span
                  className={`rounded-full px-1.5 py-0.5 text-[10px] font-semibold ${
                    testCase.expected === 0 ? "bg-safe-soft text-safe" : "bg-risk-soft text-risk"
                  }`}
                >
                  Label: {testCase.expected === 0 ? "Aman" : "Berbahaya"}
                </span>
              </div>
              <p className="mt-1 line-clamp-2 text-[11.5px] leading-snug text-muted">{testCase.purpose}</p>
            </button>
          ))}
        </div>
      </section>
    </div>
  );
}

function Pipeline({ processing }: { processing: boolean }) {
  const steps: [IconName, string, string][] = [
    ["scan", "Deteksi dan dekode QR", "Mencari koordinat QR, menggambar kotak pembatas, membaca URL."],
    ["list", "Normalisasi dan 15 fitur", "Membuang http, https, dan www lalu menghitung fitur leksikal."],
    ["cpu", "Klasifikasi XGBoost", "Menghitung skor risiko dan kontribusi TreeSHAP per fitur."],
  ];
  return (
    <div className="mt-4 flex flex-1 flex-col justify-center">
      <p className="mb-4 text-[13.5px] text-muted">
        {processing
          ? "Memproses gambar..."
          : "Unggah gambar atau pilih sampel uji. Hasil vonis akan tampil di panel ini."}
      </p>
      <ol className="relative space-y-4">
        <span className="absolute top-3 bottom-3 left-[17px] w-px bg-line" />
        {steps.map(([icon, title, description], index) => (
          <li key={title} className="relative flex gap-4">
            <span
              className={`z-10 grid size-9 shrink-0 place-items-center rounded-xl bg-brand-soft text-brand ${
                processing ? "animate-pulse" : ""
              }`}
              style={{ animationDelay: `${index * 160}ms` }}
            >
              <Icon name={icon} size={17} />
            </span>
            <div>
              <p className="text-[14px] font-semibold">{title}</p>
              <p className="text-[12.5px] text-muted">{description}</p>
            </div>
          </li>
        ))}
      </ol>
    </div>
  );
}
