"use client";

import { useEffect, useState } from "react";
import Icon from "./Icon";
import { ApiError, getMetrics } from "@/lib/api";
import type { Metrics, MetricsBlock, TestCaseResult } from "@/lib/types";

const percent = (value: number) => `${(value * 100).toFixed(2)}%`;
const number = (value: number) => new Intl.NumberFormat("id-ID").format(value);

function StatusBadge({ achieved }: { achieved: boolean }) {
  return (
    <span
      className={`flex items-center gap-1 rounded-full px-2 py-0.5 text-[10.5px] font-semibold ${
        achieved ? "bg-safe-soft text-safe" : "bg-risk-soft text-risk"
      }`}
    >
      <span className={`size-1.5 rounded-full ${achieved ? "bg-safe" : "bg-risk"}`} />
      {achieved ? "Tercapai" : "Di bawah target"}
    </span>
  );
}

function MetricCard({
  label,
  value,
  target,
  achieved,
  detail,
}: {
  label: string;
  value: string;
  target?: string;
  achieved?: boolean;
  detail: string;
}) {
  return (
    <div className="card p-4 rise">
      <p className="text-[12px] font-medium text-muted">{label}</p>
      <p className="mt-1 text-[28px] leading-none font-bold tabular-nums">{value}</p>
      <div className="mt-3 flex items-center justify-between gap-2 text-[11.5px]">
        <span className="text-muted">{target ? `Target ${target}` : detail}</span>
        {achieved !== undefined ? <StatusBadge achieved={achieved} /> : <span className="text-muted">{detail}</span>}
      </div>
    </div>
  );
}

function ConfusionCell({
  label,
  value,
  tone,
}: {
  label: string;
  value: number;
  tone: "good" | "bad";
}) {
  return (
    <div className={`rounded-2xl px-3 py-6 ${tone === "good" ? "bg-brand text-white" : "bg-brand-soft text-brand-deep"}`}>
      <p className="text-[26px] leading-none font-bold tabular-nums">{number(value)}</p>
      <p className={`mt-1.5 text-[11.5px] ${tone === "good" ? "text-white/75" : "text-brand-deep/70"}`}>{label}</p>
    </div>
  );
}

function OutcomeBadge({ outcome }: { outcome: TestCaseResult["outcome"] }) {
  const styles: Record<TestCaseResult["outcome"], string> = {
    TN: "bg-safe-soft text-safe",
    TP: "bg-safe-soft text-safe",
    FP: "bg-warn-soft text-warn",
    FN: "bg-risk-soft text-risk",
  };
  return <span className={`rounded-full px-2 py-0.5 text-[10.5px] font-semibold ${styles[outcome]}`}>{outcome}</span>;
}

function modelRow(name: string, block: MetricsBlock, main = false) {
  return (
    <tr key={name}>
      <td className="py-3 font-semibold">
        {name}
        {main && (
          <span className="ml-2 rounded-full bg-brand-soft px-2 py-0.5 text-[10.5px] font-semibold text-brand">
            model utama
          </span>
        )}
      </td>
      {[block.precision, block.recall, block.f1, block.accuracy, block.roc_auc].map((value, index) => (
        <td key={index} className={`py-3 text-right tabular-nums ${main ? "font-semibold" : "text-muted"}`}>
          {percent(value)}
        </td>
      ))}
    </tr>
  );
}

export default function Evaluation() {
  const [metrics, setMetrics] = useState<Metrics | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    getMetrics()
      .then((data) => {
        if (active) setMetrics(data);
      })
      .catch((err) => {
        if (!active) return;
        const message =
          err instanceof ApiError
            ? err.message
            : "Tidak dapat memuat metrics.json. Pastikan backend FastAPI berjalan.";
        setError(message);
      });
    return () => {
      active = false;
    };
  }, []);

  if (error) {
    return (
      <section className="card p-6 rise">
        <div className="flex gap-3 rounded-xl bg-warn-soft p-4 text-[13px] text-[#8a560c]">
          <Icon name="alert" className="mt-0.5 shrink-0" />
          <div>
            <p className="font-semibold">Metrik belum tersedia.</p>
            <p className="mt-1">{error}</p>
            <p className="mt-2 font-mono text-[11.5px]">npm run train</p>
          </div>
        </div>
      </section>
    );
  }

  if (!metrics) {
    return (
      <section className="card p-6 rise">
        <p className="text-[13px] text-muted">Memuat metrik evaluasi...</p>
      </section>
    );
  }

  const xgb = metrics.models.xgboost.test;
  const baseline = metrics.models.baseline_rule.test;
  const inferenceMean = metrics.timing.inference_features_model_shap_ms_mean;
  const maxImportance = Math.max(...metrics.feature_importance.map((item) => item.mean_abs_shap), 0.000001);
  const dataset = metrics.dataset;

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
        <MetricCard
          label="F1-Score XGBoost"
          value={percent(xgb.f1)}
          target="≥ 82%"
          achieved={xgb.f1 >= 0.82}
          detail=""
        />
        <MetricCard
          label="Recall malicious"
          value={percent(xgb.recall)}
          target="≥ 78%"
          achieved={xgb.recall >= 0.78}
          detail=""
        />
        <MetricCard
          label="Precision"
          value={percent(xgb.precision)}
          target="≥ 85%"
          achieved={xgb.precision >= 0.85}
          detail=""
        />
        <MetricCard
          label="Inferensi total"
          value={`${inferenceMean.toFixed(1)} ms`}
          target="< 500 ms"
          achieved={inferenceMean < 500}
          detail=""
        />
      </div>

      <div className="grid gap-5 xl:grid-cols-[1.2fr_1fr]">
        <section className="card p-5">
          <h2 className="text-[17px] font-semibold">Perbandingan XGBoost vs baseline rule</h2>
          <p className="text-[13px] text-muted">
            Dievaluasi pada {number(xgb.support.benign + xgb.support.malicious)} data uji (hold-out dari clean
            pool {number(dataset.sample.rows)}; train {number(dataset.split.train_rows)}).
          </p>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full min-w-[560px] text-[13px]">
              <thead>
                <tr className="border-b border-line text-left text-[11px] tracking-wider text-muted uppercase">
                  {["Model", "Precision", "Recall", "F1-Score", "Akurasi", "ROC-AUC"].map((header, index) => (
                    <th key={header} className={`pb-2 font-semibold ${index ? "text-right" : ""}`}>
                      {header}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-line">
                {modelRow("XGBoost", xgb, true)}
                {modelRow("Baseline rule", baseline)}
              </tbody>
            </table>
          </div>
          <p className="mt-4 rounded-xl bg-canvas p-3 text-[12.5px] leading-relaxed text-muted">
            {metrics.models.baseline_rule.description} Baseline ini menunjukkan bahwa aturan sederhana tidak cukup;
            model ML mempelajari kombinasi fitur yang lebih baik.
          </p>
          <p className="mt-2 text-[11.5px] leading-relaxed text-muted">
            Target disesuaikan untuk mode presisi (all data + scale_pos_weight, threshold 0,55). Target awal
            92%/93% berlaku untuk model phishing-only.
          </p>
          <p className="mt-1 text-[11.5px] leading-relaxed text-muted">
            XGBoost dilatih pada seluruh clean data; baseline tidak memakai data latih dan dievaluasi pada test
            set 8.000 yang sama.
          </p>
        </section>

        <section className="card p-5">
          <h2 className="text-[17px] font-semibold">Confusion matrix</h2>
          <p className="text-[13px] text-muted">
            XGBoost, n = {number(xgb.support.benign + xgb.support.malicious)}, ambang {percent(xgb.threshold)}
          </p>
          <div className="mt-4 grid grid-cols-[auto_1fr_1fr] items-stretch gap-2 text-center">
            <span />
            <span className="pb-1 text-[11.5px] font-medium text-muted">Prediksi benign</span>
            <span className="pb-1 text-[11.5px] font-medium text-muted">Prediksi malicious</span>
            <span className="flex items-center text-[11.5px] font-medium text-muted [writing-mode:vertical-rl] rotate-180">
              Aktual benign
            </span>
            <ConfusionCell label="True Negative" value={xgb.confusion_matrix.tn} tone="good" />
            <ConfusionCell label="False Positive" value={xgb.confusion_matrix.fp} tone="bad" />
            <span className="flex items-center text-[11.5px] font-medium text-muted [writing-mode:vertical-rl] rotate-180">
              Aktual malicious
            </span>
            <ConfusionCell label="False Negative" value={xgb.confusion_matrix.fn} tone="bad" />
            <ConfusionCell label="True Positive" value={xgb.confusion_matrix.tp} tone="good" />
          </div>
          <p className="mt-4 rounded-xl bg-canvas p-3 text-[12.5px] leading-relaxed text-muted">
            False negative lebih berbahaya daripada false positive pada konteks keamanan, sehingga recall kelas
            malicious menjadi metrik prioritas. Ambang dipilih pada validation split, bukan test split.
          </p>
        </section>
      </div>

      <section className="card p-5">
        <div className="flex flex-wrap items-end justify-between gap-2">
          <div>
            <h2 className="text-[17px] font-semibold">Feature importance</h2>
            <p className="text-[13px] text-muted">
              Pengaruh relatif tiap fitur pada keputusan XGBoost (mean |SHAP| pada test set).
            </p>
          </div>
          <span className="rounded-full bg-brand-soft px-3 py-1 text-[11.5px] font-medium text-brand">
            {metrics.shap.method}
          </span>
        </div>
        <div className="mt-4 grid gap-x-10 gap-y-2.5 lg:grid-cols-2">
          {metrics.feature_importance.slice(0, 12).map((item) => (
            <div key={item.feature} className="grid grid-cols-[180px_1fr_48px] items-center gap-3 text-[12px]">
              <span className="truncate font-mono text-[11.5px]">{item.feature}</span>
              <div className="h-2.5 rounded-full bg-canvas">
                <div
                  className="h-full rounded-full bg-brand"
                  style={{
                    width: `${Math.max(2, (item.mean_abs_shap / maxImportance) * 100)}%`,
                    opacity: 0.5 + (item.mean_abs_shap / maxImportance) * 0.5,
                  }}
                />
              </div>
              <span className="text-right text-muted tabular-nums">
                {(item.mean_abs_shap_normalized * 100).toFixed(1)}%
              </span>
            </div>
          ))}
        </div>
        <p className="mt-5 text-[11.5px] text-muted">
          Additivity error TreeSHAP: {metrics.shap.additivity_max_abs_error.toExponential(2)} · base value{" "}
          {metrics.shap.base_value_logit.toFixed(3)} logit · inference p95{" "}
          {metrics.timing.inference_features_model_shap_ms_p95.toFixed(1)} ms.
        </p>
      </section>

      <section className="card p-5">
        <h2 className="text-[17px] font-semibold">Pengujian kasus tepi</h2>
        <p className="text-[13px] text-muted">
          8 kasus kurasi manual (TC = Test Case) untuk analisis kualitatif TP/TN/FP/FN. Metrik
          precision/recall/F1 dihitung pada 8.000 data uji terpisah, bukan pada 8 kasus ini. Prediksi di
          bawah adalah hasil model aktual saat training, bukan asumsi.
        </p>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full min-w-[760px] text-[12.5px]">
            <thead>
              <tr className="border-b border-line text-left text-[11px] tracking-wider text-muted uppercase">
                <th className="pb-2 font-semibold">Kode</th>
                <th className="pb-2 font-semibold">URL</th>
                <th className="pb-2 text-right font-semibold">Label asli</th>
                <th className="pb-2 text-right font-semibold">Probabilitas</th>
                <th className="pb-2 text-center font-semibold">Hasil</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {metrics.test_cases.map((testCase) => (
                <tr key={testCase.code}>
                  <td className="py-2.5 pr-3 font-semibold whitespace-nowrap">{testCase.code}</td>
                  <td className="max-w-[420px] py-2.5 pr-3">
                    <code className="block truncate font-mono text-[11.5px] text-muted">{testCase.url}</code>
                    <span className="text-[11px] text-muted">{testCase.purpose}</span>
                  </td>
                  <td className="py-2.5 pr-3 text-right whitespace-nowrap text-muted">
                    {testCase.expected === 0 ? "Aman" : "Berbahaya"}
                  </td>
                  <td className="py-2.5 pr-3 text-right font-semibold tabular-nums">
                    {(testCase.probability * 100).toFixed(1)}%
                  </td>
                  <td className="py-2.5 text-center">
                    <OutcomeBadge outcome={testCase.outcome} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="card p-5">
        <h2 className="text-[17px] font-semibold">Ringkasan dataset</h2>
        <p className="text-[13px] text-muted">
          Semua angka dihasilkan oleh pipeline cleaning yang sama; tidak ada cleaning manual.
        </p>
        <div className="mt-4 grid grid-cols-2 gap-3 text-[12px] sm:grid-cols-3 lg:grid-cols-6">
          {[
            ["Mentah", number(dataset.raw.rows)],
            ["Setelah label", number(dataset.after_label_filter.rows)],
            ["Setelah invalid", number(dataset.after_invalid_filter.rows)],
            ["Setelah dedup", number(dataset.after_conflict_and_dedup.rows)],
            ["Clean pool", number(dataset.sample.rows)],
            ["Train / test", `${number(dataset.split.train_rows)} / ${number(dataset.split.test_rows)}`],
          ].map(([label, value]) => (
            <div key={label} className="rounded-xl bg-canvas px-3 py-2.5">
              <p className="text-muted">{label}</p>
              <p className="mt-0.5 text-[15px] font-semibold tabular-nums">{value}</p>
            </div>
          ))}
        </div>
        <div className="mt-4 grid gap-3 text-[12px] text-muted sm:grid-cols-3">
          <p>
            Konflik label dibuang: <b className="text-ink">{number(dataset.after_conflict_and_dedup.conflict_groups)}</b>{" "}
            grup.
          </p>
          <p>
            Test rows: <b className="text-ink">{number(dataset.split.test_rows)}</b> · seed{" "}
            <b className="text-ink">{dataset.config.seed}</b>.
          </p>
          <p className="truncate">
            SHA-256 input: <span className="font-mono">{dataset.input.sha256.slice(0, 16)}…</span>
          </p>
        </div>
        <p className="mt-3 rounded-xl bg-brand-soft/50 p-3 text-[11.5px] leading-relaxed text-brand-deep">
          Model produksi (all-data) memakai {number(dataset.split.train_rows)} baris train (
          {number(dataset.split.train_label_counts.benign)} benign +{" "}
          {number(dataset.split.train_label_counts.malicious)} malicious) dari clean pool{" "}
          {number(dataset.after_conflict_and_dedup.rows)}; test {number(dataset.split.test_rows)} baris.
        </p>
      </section>
    </div>
  );
}
