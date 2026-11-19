"use client";

import { useCallback, useState } from "react";
import Icon, { type IconName } from "./Icon";
import Scanner from "./Scanner";
import Evaluation from "./Evaluation";
import Logs from "./Logs";
import type { LogEntry } from "@/lib/types";

const TABS = [
  {
    id: "scan",
    label: "Pemindai QR",
    icon: "scan",
    title: "Pemindai dan analisis QR",
    sub: "Periksa URL berbahaya di balik kode QR sebelum Anda membukanya.",
  },
  {
    id: "eval",
    label: "Evaluasi model",
    icon: "chart",
    title: "Evaluasi model dan analisis",
    sub: "Metrik, confusion matrix, feature importance, dan pengujian kasus tepi.",
  },
  {
    id: "logs",
    label: "Riwayat",
    icon: "list",
    title: "Riwayat pemindaian",
    sub: "Catatan aktivitas pemindaian pada sesi ini.",
  },
] as const;

type TabId = (typeof TABS)[number]["id"];

function Logo() {
  return (
    <div className="flex items-center gap-2.5">
      <div className="grid size-9 place-items-center rounded-[11px] bg-brand text-white shadow-[0_6px_14px_-4px_rgba(91,77,224,0.6)]">
        <Icon name="shield" size={19} />
      </div>
      <p className="text-[18px] font-bold tracking-tight">
        Sentinel<span className="text-brand">QR</span>
      </p>
    </div>
  );
}

export default function App() {
  const [tab, setTab] = useState<TabId>("scan");
  const [logs, setLogs] = useState<LogEntry[]>([]);

  const addLog = useCallback((entry: Omit<LogEntry, "id" | "time">) => {
    setLogs((previous) => [
      { ...entry, id: Date.now() + Math.random(), time: new Date() },
      ...previous,
    ]);
  }, []);

  const current = TABS.find((item) => item.id === tab)!;
  const threats = logs.filter((entry) => entry.verdict === "BERBAHAYA").length;

  return (
    <div className="min-h-screen lg:flex">
      <aside className="sticky top-0 hidden h-screen w-[256px] shrink-0 flex-col border-r border-line bg-white p-5 lg:flex">
        <Logo />
        <nav className="mt-9 space-y-1">
          {TABS.map((item) => (
            <button
              key={item.id}
              onClick={() => setTab(item.id)}
              className={`flex w-full items-center gap-3 rounded-xl px-3.5 py-2.5 text-[14px] font-medium transition ${
                tab === item.id ? "bg-brand-soft text-brand" : "text-muted hover:bg-canvas hover:text-ink"
              }`}
            >
              <Icon name={item.icon as IconName} size={18} />
              {item.label}
              {item.id === "logs" && logs.length > 0 && (
                <span className="ml-auto rounded-full bg-brand px-1.5 py-0.5 text-[10px] font-semibold text-white">
                  {logs.length}
                </span>
              )}
            </button>
          ))}
        </nav>

        <div className="mt-auto space-y-3">
          <div className="rounded-2xl bg-brand-soft p-4">
            <p className="text-[11px] font-semibold tracking-[0.14em] text-brand uppercase">Sesi ini</p>
            <div className="mt-2 flex gap-5">
              <div>
                <p className="text-[22px] leading-none font-bold">{logs.length}</p>
                <p className="mt-1 text-[11.5px] text-muted">dipindai</p>
              </div>
              <div>
                <p className="text-[22px] leading-none font-bold text-risk">{threats}</p>
                <p className="mt-1 text-[11.5px] text-muted">berbahaya</p>
              </div>
            </div>
          </div>
          <p className="px-1 text-[11px] leading-snug text-muted">
            Keamanan Informasi
            <br />
            Informatika, Universitas Siliwangi
          </p>
        </div>
      </aside>

      <div className="min-w-0 flex-1">
        <header className="flex items-center justify-between gap-4 px-5 pt-6 pb-2 lg:px-9 lg:pt-8">
          <div className="lg:hidden">
            <Logo />
          </div>
          <div className="hidden lg:block">
            <h1 className="text-[26px] font-bold tracking-tight">{current.title}</h1>
            <p className="mt-1 text-[14px] text-muted">{current.sub}</p>
          </div>
        </header>
        <div className="px-5 pt-3 lg:hidden">
          <h1 className="text-[22px] font-bold tracking-tight">{current.title}</h1>
          <p className="mt-0.5 text-[13px] text-muted">{current.sub}</p>
        </div>

        <main className="min-w-0 overflow-x-hidden px-5 pt-5 pb-28 lg:px-9 lg:pb-12">
          <div className={tab === "scan" ? "" : "hidden"}>
            <Scanner onScan={addLog} active={tab === "scan"} />
          </div>
          {tab === "eval" && <Evaluation />}
          {tab === "logs" && <Logs logs={logs} onClear={() => setLogs([])} />}
        </main>
      </div>

      <nav className="fixed inset-x-3 bottom-3 z-20 flex rounded-2xl border border-line bg-white/95 p-1.5 shadow-lg backdrop-blur lg:hidden">
        {TABS.map((item) => (
          <button
            key={item.id}
            onClick={() => setTab(item.id)}
            className={`flex flex-1 flex-col items-center gap-1 rounded-xl py-2 text-[11px] font-medium ${
              tab === item.id ? "bg-brand-soft text-brand" : "text-muted"
            }`}
          >
            <Icon name={item.icon as IconName} size={19} />
            {item.label}
          </button>
        ))}
      </nav>
    </div>
  );
}
