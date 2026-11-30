import { useState } from "react";
import { ArrowUpRight, MapPin, Play, RotateCcw, SlidersHorizontal, Users } from "lucide-react";
import type { HealthResponse, ResearchConfig } from "../types";

interface ResearchComposerProps {
  health: HealthResponse | null;
  config: ResearchConfig;
  onChangeConfig: (patch: Partial<ResearchConfig>) => void;
  running: boolean;
  hasActiveReport: boolean;
  onRun: () => void;
  onClear: () => void;
  onOpenSettings: () => void;
}

const SPECIALISTS: Array<{ key: keyof ResearchConfig; label: string; desc: string }> = [
  { key: "use_competitive", label: "Competitive & SWOT", desc: "Financials, rivals, SWOT" },
  { key: "use_trends", label: "Market Trends & News", desc: "News & regulatory signals" },
  { key: "use_consumer", label: "Consumer Sentiment", desc: "Reviews & pain points" },
  { key: "use_market_size", label: "Market Sizing", desc: "TAM / SAM / SOM & CAGR" },
  { key: "use_strategy_gtm", label: "Strategy & GTM", desc: "5 Forces, pricing & roadmap" },
];

export function ResearchComposer({
  health,
  config,
  onChangeConfig,
  running,
  hasActiveReport,
  onRun,
  onClear,
  onOpenSettings,
}: ResearchComposerProps) {
  const [showSpecialists, setShowSpecialists] = useState(false);

  const opts = health?.options;
  const activeCount = SPECIALISTS.filter((s) => Boolean(config[s.key])).length;
  const openAiMissing = health !== null && !health.providers.openai;

  return (
    <div className="space-y-4">
      <div className="bg-white border border-slate-200 rounded-2xl shadow-xs p-5">
        <div className="flex items-center justify-between mb-2">
          <label className="text-xs font-semibold uppercase tracking-wider text-slate-500">
            Research Objective
          </label>
          <span className="text-[11px] text-slate-400">
            {activeCount}/5 specialist analysts active
          </span>
        </div>

        <textarea
          rows={3}
          value={config.query}
          onChange={(e) => onChangeConfig({ query: e.target.value })}
          placeholder="Describe the market, product, company, or expansion decision you want analyzed..."
          className="w-full rounded-xl border border-slate-200 bg-slate-50/70 px-4 py-3 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:bg-white focus:border-slate-400 transition resize-none"
        />

        {/* Inline Context & Parameter Toolbar */}
        <div className="mt-3 grid grid-cols-2 md:grid-cols-5 gap-2">
          <div className="relative">
            <MapPin className="h-3.5 w-3.5 text-slate-400 absolute left-2.5 top-2.5" />
            <input
              type="text"
              value={config.location}
              onChange={(e) => onChangeConfig({ location: e.target.value })}
              placeholder="Region / City"
              className="w-full rounded-lg border border-slate-200 bg-white pl-8 pr-2.5 py-1.5 text-xs text-slate-800 placeholder:text-slate-400 focus:outline-none focus:border-slate-400"
            />
          </div>

          <select
            value={config.industry}
            onChange={(e) => onChangeConfig({ industry: e.target.value })}
            aria-label="Industry"
            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-800 focus:outline-none focus:border-slate-400"
          >
            {(opts?.industries ?? ["Auto-Detect / General"]).map((ind) => (
              <option key={ind} value={ind}>
                {ind}
              </option>
            ))}
          </select>

          <select
            value={config.business_stage}
            onChange={(e) => onChangeConfig({ business_stage: e.target.value })}
            aria-label="Business Stage"
            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-800 focus:outline-none focus:border-slate-400"
          >
            {(opts?.business_stages ?? ["General Market Research"]).map((st) => (
              <option key={st} value={st}>
                {st}
              </option>
            ))}
          </select>

          <select
            value={config.depth}
            onChange={(e) => onChangeConfig({ depth: e.target.value })}
            aria-label="Depth"
            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-800 focus:outline-none focus:border-slate-400"
          >
            {(opts?.depths ?? ["Basic", "Standard", "Comprehensive"]).map((d) => (
              <option key={d} value={d}>
                Depth: {d}
              </option>
            ))}
          </select>

          <select
            value={config.model}
            onChange={(e) => onChangeConfig({ model: e.target.value })}
            aria-label="Model"
            className="rounded-lg border border-slate-200 bg-white px-2.5 py-1.5 text-xs text-slate-800 focus:outline-none focus:border-slate-400"
          >
            {(opts?.models ?? ["gpt-4o", "gpt-4o-mini"]).map((m) => (
              <option key={m} value={m}>
                Model: {m}
              </option>
            ))}
          </select>
        </div>

        {/* Action Row */}
        <div className="mt-4 pt-3 border-t border-slate-100 flex flex-wrap items-center justify-between gap-3">
          <div className="relative flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => setShowSpecialists((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-slate-50 hover:bg-slate-100 px-3 py-1.5 text-xs font-medium text-slate-700 transition"
            >
              <Users className="h-3.5 w-3.5 text-slate-500" />
              Specialists ({activeCount}/5)
              <SlidersHorizontal className="h-3 w-3 text-slate-400" />
            </button>

            <select
              value={config.currency}
              onChange={(e) => onChangeConfig({ currency: e.target.value })}
              aria-label="Currency"
              className="rounded-lg border border-slate-200 bg-slate-50 px-2.5 py-1.5 text-xs text-slate-700 focus:outline-none"
            >
              {(opts?.currencies ?? ["USD ($)"]).map((c) => (
                <option key={c} value={c}>
                  {c}
                </option>
              ))}
            </select>

            {showSpecialists && (
              <div className="absolute left-0 top-10 z-20 w-72 rounded-xl border border-slate-200 bg-white shadow-lg p-3 space-y-1.5">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400 px-1 pb-1">
                  Active Agents
                </p>
                {SPECIALISTS.map((sp) => (
                  <label
                    key={sp.key}
                    className="flex items-start gap-2.5 rounded-lg px-2 py-1.5 hover:bg-slate-50 cursor-pointer"
                  >
                    <input
                      type="checkbox"
                      checked={Boolean(config[sp.key])}
                      onChange={(e) => onChangeConfig({ [sp.key]: e.target.checked })}
                      className="mt-0.5 rounded border-slate-300 text-blue-600 focus:ring-blue-500"
                    />
                    <div>
                      <p className="text-xs font-medium text-slate-800">{sp.label}</p>
                      <p className="text-[11px] text-slate-500">{sp.desc}</p>
                    </div>
                  </label>
                ))}
              </div>
            )}
          </div>

          <div className="flex items-center gap-2">
            {openAiMissing && (
              <button
                type="button"
                onClick={onOpenSettings}
                className="text-xs font-medium text-amber-700 bg-amber-50 border border-amber-200 rounded-lg px-3 py-1.5 hover:bg-amber-100 transition"
              >
                Configure OpenAI Key
              </button>
            )}

            {hasActiveReport && (
              <button
                type="button"
                onClick={onClear}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 px-3.5 py-2 text-xs font-medium text-slate-700 transition"
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Clear
              </button>
            )}

            <button
              type="button"
              disabled={running || !config.query.trim() || activeCount === 0 || openAiMissing}
              onClick={onRun}
              className="inline-flex items-center gap-2 rounded-lg bg-slate-900 hover:bg-slate-800 disabled:opacity-45 px-4 py-2 text-xs font-semibold text-white transition"
            >
              <Play className="h-3.5 w-3.5" />
              {running ? "Analyzing..." : "Run Research"}
            </button>
          </div>
        </div>
      </div>

      {/* Starter Prompt Cards shown when no report is active */}
      {!hasActiveReport && !running && opts?.templates && (
        <div>
          <p className="text-xs font-medium text-slate-500 mb-2">Suggested research briefs</p>
          <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-3">
            {opts.templates.map((tpl) => (
              <button
                key={tpl.id}
                type="button"
                onClick={() =>
                  onChangeConfig({
                    query: tpl.query,
                    location: tpl.location,
                    industry: tpl.industry,
                    business_stage: tpl.business_stage,
                  })
                }
                className="group rounded-xl border border-slate-200 bg-white hover:border-slate-300 hover:shadow-xs p-3.5 text-left transition"
              >
                <div className="flex items-start justify-between gap-2">
                  <p className="text-xs font-semibold text-slate-900 group-hover:text-blue-700">
                    {tpl.label}
                  </p>
                  <ArrowUpRight className="h-3.5 w-3.5 text-slate-400 shrink-0" />
                </div>
                <p className="text-[11px] text-slate-500 mt-1 line-clamp-2">{tpl.query}</p>
                <p className="text-[10px] font-medium text-slate-400 mt-2">
                  {tpl.location} · {tpl.industry}
                </p>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

