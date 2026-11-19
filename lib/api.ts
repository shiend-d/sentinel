import type { Health, Metrics, ScanResponse } from "./types";

export class ApiError extends Error {
  status: number;
  code: string;

  constructor(status: number, code: string, message: string) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

async function toApiError(response: Response): Promise<ApiError> {
  let body: unknown = null;
  try {
    body = await response.json();
  } catch {
    body = null;
  }
  const payload = body as
    | { error?: { code?: string; message?: string }; detail?: string }
    | null;
  const message =
    payload?.error?.message ??
    payload?.detail ??
    `Permintaan gagal (HTTP ${response.status}).`;
  const code = payload?.error?.code ?? "HTTP_ERROR";
  return new ApiError(response.status, code, message);
}

async function readJson<T>(response: Response): Promise<T> {
  if (!response.ok) throw await toApiError(response);
  return (await response.json()) as T;
}

export async function scanImage(file: Blob, filename: string): Promise<ScanResponse> {
  const form = new FormData();
  form.append("file", file, filename);
  const response = await fetch("/api/scan", { method: "POST", body: form });
  return readJson<ScanResponse>(response);
}

export async function scanUrl(url: string): Promise<ScanResponse> {
  const response = await fetch("/api/scan-url", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ url }),
  });
  return readJson<ScanResponse>(response);
}

export async function getMetrics(): Promise<Metrics> {
  const response = await fetch("/api/metrics");
  return readJson<Metrics>(response);
}

export async function getHealth(): Promise<Health> {
  const response = await fetch("/api/health");
  return readJson<Health>(response);
}

