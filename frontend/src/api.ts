import type {
  ChatMessage,
  HealthResponse,
  ReportSummary,
  ResearchConfig,
  ResearchReport,
  StreamProgressEvent,
  UserProfile,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    credentials: "include",
    ...init,
  });
  if (!resp.ok) {
    let message = `Request failed (${resp.status})`;
    try {
      const parsed = (await resp.json()) as { detail?: string };
      if (parsed.detail) message = parsed.detail;
    } catch {
      const text = await resp.text();
      if (text) message = text;
    }
    throw new Error(message);
  }
  return (await resp.json()) as T;
}

// ---- Authentication ----

export function getMe(): Promise<{ user: UserProfile }> {
  return requestJson("/api/auth/me");
}

export function loginUser(
  email: string,
  password: string
): Promise<{ user: UserProfile; token: string }> {
  return requestJson("/api/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
}

export function registerUser(
  fullName: string,
  email: string,
  password: string,
  role: string
): Promise<{ user: UserProfile; token: string }> {
  return requestJson("/api/auth/register", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ full_name: fullName, email, password, role }),
  });
}

export function loginDemo(): Promise<{ user: UserProfile; token: string }> {
  return requestJson("/api/auth/demo", { method: "POST" });
}

export function logoutUser(): Promise<{ ok: boolean }> {
  return requestJson("/api/auth/logout", { method: "POST" });
}

// ---- Metadata & Settings ----

export function fetchHealth(): Promise<HealthResponse> {
  return requestJson<HealthResponse>("/api/health");
}

export function saveOpenAiKey(openaiApiKey: string): Promise<{ ok: boolean; openai: boolean }> {
  return requestJson("/api/settings/api-key", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ openai_api_key: openaiApiKey }),
  });
}

// ---- Reports & Research ----

export function listReports(search = ""): Promise<ReportSummary[]> {
  const qs = search.trim() ? `?search=${encodeURIComponent(search.trim())}` : "";
  return requestJson<ReportSummary[]>(`/api/reports${qs}`);
}

export function getReport(reportId: string): Promise<ResearchReport> {
  return requestJson<ResearchReport>(`/api/reports/${encodeURIComponent(reportId)}`);
}

export function toggleStar(reportId: string): Promise<{ id: string; starred: boolean }> {
  return requestJson(`/api/reports/${encodeURIComponent(reportId)}/star`, { method: "POST" });
}

export function deleteReport(reportId: string): Promise<{ deleted: boolean; id: string }> {
  return requestJson(`/api/reports/${encodeURIComponent(reportId)}`, { method: "DELETE" });
}

export function askFollowup(
  reportId: string,
  question: string
): Promise<{ answer: string; chat_history: ChatMessage[] }> {
  return requestJson(`/api/reports/${encodeURIComponent(reportId)}/followup`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
}

export function getExportUrl(reportId: string, fmt: "md" | "html" | "pdf" | "csv" | "json"): string {
  return `/api/reports/${encodeURIComponent(reportId)}/export/${fmt}`;
}

export async function streamResearch(
  config: ResearchConfig,
  onEvent: (ev: StreamProgressEvent) => void,
  signal?: AbortSignal
): Promise<ResearchReport> {
  const resp = await fetch("/api/research/stream", {
    method: "POST",
    credentials: "include",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(config),
    signal,
  });

  if (!resp.ok || !resp.body) {
    const text = await resp.text();
    throw new Error(text || `Failed to start research stream (${resp.status})`);
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalReport: ResearchReport | null = null;

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });

    const lines = buffer.split("\n\n");
    buffer = lines.pop() ?? "";

    for (const chunk of lines) {
      const dataLine = chunk
        .split("\n")
        .find((l) => l.startsWith("data: "));
      if (!dataLine) continue;
      const ev = JSON.parse(dataLine.slice(6)) as StreamProgressEvent;
      onEvent(ev);
      if (ev.type === "error") {
        throw new Error(ev.message || "Research execution failed.");
      }
      if (ev.type === "complete" && ev.report) {
        finalReport = ev.report;
      }
    }
  }

  if (!finalReport) {
    throw new Error("Stream ended without returning a completed report.");
  }
  return finalReport;
}
