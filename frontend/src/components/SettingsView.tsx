import { useState } from "react";
import { AlertCircle, CheckCircle2, KeyRound } from "lucide-react";
import type { HealthResponse } from "../types";

interface SettingsViewProps {
  health: HealthResponse | null;
  onSaveApiKey: (key: string) => Promise<void>;
}

export function SettingsView({ health, onSaveApiKey }: SettingsViewProps) {
  const [apiKey, setApiKey] = useState("");
  const [saving, setSaving] = useState(false);
  const [message, setMessage] = useState("");

  const providers = health?.providers;

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!apiKey.trim()) return;
    setSaving(true);
    setMessage("");
    try {
      await onSaveApiKey(apiKey.trim());
      setApiKey("");
      setMessage("OpenAI API key updated for this running server session.");
    } catch (err) {
      setMessage(err instanceof Error ? err.message : "Failed to save key.");
    } finally {
      setSaving(false);
    }
  };

  return (
    <div className="max-w-3xl space-y-6">
      <div>
        <h1 className="text-xl font-semibold text-slate-900">Workspace Settings & Integrations</h1>
        <p className="text-xs text-slate-500 mt-0.5">
          Monitor live external data providers and manage runtime API credentials.
        </p>
      </div>

      {/* Data Provider Health */}
      <div className="rounded-2xl border border-slate-200 bg-white p-6 space-y-4">
        <h2 className="text-sm font-semibold text-slate-900">External Provider Status</h2>
        <div className="grid sm:grid-cols-2 gap-3">
          {[
            {
              name: "OpenAI LLM Engine",
              ok: providers?.openai,
              desc: "Required for multi-agent analysis and report synthesis.",
            },
            {
              name: "SerpAPI Web & News",
              ok: providers?.serpapi,
              desc: "Optional (falls back to DuckDuckGo & Google News RSS).",
            },
            {
              name: "NewsAPI",
              ok: providers?.newsapi,
              desc: "Optional real-time global news feed.",
            },
            {
              name: "Google Maps Places",
              ok: providers?.google_maps,
              desc: "Optional local competitor ratings and customer reviews.",
            },
          ].map((item) => (
            <div
              key={item.name}
              className="rounded-xl border border-slate-200 bg-slate-50/60 p-4 flex items-start gap-3"
            >
              {item.ok ? (
                <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0 mt-0.5" />
              ) : (
                <AlertCircle className="h-4 w-4 text-amber-600 shrink-0 mt-0.5" />
              )}
              <div>
                <p className="text-xs font-semibold text-slate-900">{item.name}</p>
                <p className="text-[11px] text-slate-500 mt-0.5">{item.desc}</p>
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Runtime Key Configuration */}
      <form
        onSubmit={handleSave}
        className="rounded-2xl border border-slate-200 bg-white p-6 space-y-4"
      >
        <div className="flex items-center gap-2">
          <KeyRound className="h-4 w-4 text-slate-700" />
          <h2 className="text-sm font-semibold text-slate-900">Update OpenAI API Key</h2>
        </div>
        <p className="text-xs text-slate-500">
          For permanent configuration, set <code>OPENAI_API_KEY</code> in your <code>.env</code>{" "}
          file. You can also set or override it here for the active server session.
        </p>
        <div className="flex flex-col sm:flex-row gap-2.5">
          <input
            type="password"
            value={apiKey}
            onChange={(e) => setApiKey(e.target.value)}
            placeholder="sk-..."
            className="flex-1 rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:border-slate-900"
          />
          <button
            type="submit"
            disabled={saving || !apiKey.trim()}
            className="rounded-lg bg-slate-900 hover:bg-slate-800 disabled:opacity-50 px-4 py-2 text-xs font-semibold text-white transition"
          >
            {saving ? "Saving..." : "Save API Key"}
          </button>
        </div>
        {message && <p className="text-xs text-emerald-700">{message}</p>}
      </form>
    </div>
  );
}

