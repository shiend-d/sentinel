"use client";

import Icon from "./Icon";
import type { LogEntry } from "@/lib/types";

const formatTime = (date: Date) =>
  date.toLocaleString("id-ID", {
    day: "2-digit",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });

function csvCell(value: string): string {
  const neutralized = /^[=+\-@\t\r]/.test(value) ? `'${value}` : value;
  return `"${neutralized.replace(/"/g, '""')}"`;
}

export default function Logs({ logs, onClear }: { logs: LogEntry[]; onClear: () => void }) {
  const exportCsv = () => {
    const rows = [
      ["waktu", "sumber", "url", "vonis", "probabilitas_risiko"],
      ...logs.map((entry) => [
        entry.time.toISOString(),
        entry.source,
        entry.url,
        entry.verdict,
        (entry.risk * 100).toFixed(2),
      ]),
    ];
    const csv = rows.map((row) => row.map((cell) => csvCell(cell)).join(",")).join("\n");
    const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "sentinelqr_scan_logs.csv";
    anchor.click();
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  return (
    <section className="card rise p-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-[17px] font-semibold">Riwayat pemindaian</h2>
          <p className="text-[13px] text-muted">
            Tercatat selama sesi ini. Data hilang saat halaman dimuat ulang.
          </p>
        </div>
        <div className="flex gap-2">
          <button
            disabled={!logs.length}
            onClick={onClear}
            className="flex items-center gap-1.5 rounded-full border border-line px-4 py-2 text-[13px] font-medium text-muted transition enabled:hover:text-risk disabled:opacity-40"
          >
            <Icon name="trash" size={14} /> Bersihkan
          </button>
          <button
            disabled={!logs.length}
            onClick={exportCsv}
            className="flex items-center gap-1.5 rounded-full bg-brand px-4 py-2 text-[13px] font-semibold text-white transition enabled:hover:bg-brand-deep disabled:opacity-40"
          >
            <Icon name="download" size={14} /> Unduh CSV
          </button>
        </div>
      </div>

      {logs.length === 0 ? (
        <div className="mt-6 grid place-items-center rounded-2xl bg-canvas px-6 py-14 text-center">
          <div className="grid size-12 place-items-center rounded-2xl bg-white text-muted">
            <Icon name="list" size={22} />
          </div>
          <p className="mt-3 text-[15px] font-semibold">Belum ada pemindaian</p>
          <p className="mt-1 max-w-sm text-[13px] text-muted">
            Setiap QR yang dipindai pada tab pemindai akan muncul di sini lengkap dengan waktu, vonis, dan skor
            risikonya.
          </p>
        </div>
      ) : (
        <div className="mt-5 overflow-x-auto">
          <table className="w-full min-w-[640px] text-[13px]">
            <thead>
              <tr className="border-b border-line text-left text-[11px] tracking-wider text-muted uppercase">
                <th className="pb-2 font-semibold">Waktu</th>
                <th className="pb-2 font-semibold">URL</th>
                <th className="pb-2 font-semibold">Vonis</th>
                <th className="pb-2 text-right font-semibold">Risiko</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-line">
              {logs.map((entry) => (
                <tr key={entry.id}>
                  <td className="py-3 pr-4 whitespace-nowrap text-muted">{formatTime(entry.time)}</td>
                  <td className="max-w-[360px] py-3 pr-4">
                    <code className="block truncate font-mono text-[12px]">{entry.url}</code>
                    <span className="text-[11px] text-muted">{entry.source}</span>
                  </td>
                  <td className="py-3 pr-4">
                    <span
                      className={`rounded-full px-2.5 py-1 text-[11px] font-semibold ${
                        entry.verdict === "BERBAHAYA" ? "bg-risk-soft text-risk" : "bg-safe-soft text-safe"
                      }`}
                    >
                      {entry.verdict}
                    </span>
                  </td>
                  <td className="py-3 text-right font-semibold tabular-nums">
                    {(entry.risk * 100).toFixed(1)}%
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
}
