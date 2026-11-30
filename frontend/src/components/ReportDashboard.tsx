import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  BarChart3,
  Bot,
  Download,
  ExternalLink,
  FileText,
  Globe2,
  MessageSquare,
  Rocket,
  Send,
  ShieldAlert,
  Swords,
  TrendingUp,
} from "lucide-react";
import { getExportUrl } from "../api";
import type { ResearchReport } from "../types";
import {
  CompetitorBenchmarkChart,
  ForecastAreaChart,
  PortersRadarChart,
  RegionalDonutChart,
  SentimentDonutChart,
  TamSamSomChart,
} from "./ChartsPanel";

type TabId =
  | "overview"
  | "sizing"
  | "competitive"
  | "consumer"
  | "gtm"
  | "report"
  | "sources"
  | "chat";

interface ReportDashboardProps {
  report: ResearchReport;
  onAskFollowup: (question: string) => Promise<void>;
}

const TABS: Array<{ id: TabId; label: string; icon: typeof BarChart3 }> = [
  { id: "overview", label: "Overview", icon: BarChart3 },
  { id: "sizing", label: "Market Sizing", icon: TrendingUp },
  { id: "competitive", label: "Competitive & SWOT", icon: Swords },
  { id: "consumer", label: "Consumer & Trends", icon: Globe2 },
  { id: "gtm", label: "Go-To-Market", icon: Rocket },
  { id: "report", label: "Full Report", icon: FileText },
  { id: "sources", label: "Sources & Telemetry", icon: ShieldAlert },
  { id: "chat", label: "Analyst Chat", icon: MessageSquare },
];

export function ReportDashboard({ report, onAskFollowup }: ReportDashboardProps) {
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [question, setQuestion] = useState("");
  const [asking, setAsking] = useState(false);

  const s = report.structured;
  const ms = s.market_sizing;
  const sent = s.sentiment;
  const tel = report.telemetry;

  const sentTotal = sent.positive_pct + sent.neutral_pct + sent.negative_pct;
  const avgThreat =
    s.competitors.length > 0
      ? `${(
          s.competitors.reduce((acc, c) => acc + c.threat_score, 0) / s.competitors.length
        ).toFixed(1)}/10`
      : "N/A";

  const handleChatSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!question.trim() || asking) return;
    const q = question.trim();
    setQuestion("");
    setAsking(true);
    try {
      await onAskFollowup(q);
    } finally {
      setAsking(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Report Header & Exports */}
      <div className="flex flex-col md:flex-row md:items-end justify-between gap-3">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight text-slate-900">
            {s.report_title}
          </h2>
          <p className="text-xs text-slate-500 mt-1">
            ID <code className="text-slate-700 font-medium">{report.id}</code> · Model{" "}
            <code className="text-slate-700 font-medium">{tel.model}</code> ·{" "}
            {tel.duration_seconds}s · {tel.data_providers_used.join(", ") || "AI Synthesis"}
          </p>
        </div>
        <div className="flex flex-wrap gap-1.5">
          {(["md", "html", "pdf", "csv", "json"] as const).map((fmt) => (
            <a
              key={fmt}
              href={getExportUrl(report.id, fmt)}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 px-3 py-1.5 text-xs font-medium text-slate-700 transition"
            >
              <Download className="h-3.5 w-3.5 text-slate-500" />
              .{fmt.toUpperCase()}
            </a>
          ))}
        </div>
      </div>

      {/* KPI Strip */}
      <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
        {[
          {
            label: "TAM",
            value: ms.tam_billions != null ? `$${ms.tam_billions.toFixed(1)}B` : "N/A",
            sub: "Total Addressable",
          },
          {
            label: "SAM",
            value: ms.sam_billions != null ? `$${ms.sam_billions.toFixed(1)}B` : "N/A",
            sub: "Serviceable Market",
          },
          {
            label: "Projected CAGR",
            value: ms.cagr_pct != null ? `${ms.cagr_pct.toFixed(1)}%` : "N/A",
            sub: "Annual Growth Rate",
          },
          {
            label: "Positive Sentiment",
            value: sentTotal > 0 ? `${sent.positive_pct.toFixed(0)}%` : "N/A",
            sub: `Sample: ${sent.sample_size ?? "Synthesized"}`,
          },
          {
            label: "Avg Threat",
            value: avgThreat,
            sub: `${s.competitors.length} Competitors`,
          },
        ].map((kpi) => (
          <div
            key={kpi.label}
            className="rounded-xl border border-slate-200 bg-white p-4 shadow-xs"
          >
            <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
              {kpi.label}
            </p>
            <p className="text-2xl font-semibold text-slate-900 mt-1">{kpi.value}</p>
            <p className="text-xs text-slate-500 mt-0.5">{kpi.sub}</p>
          </div>
        ))}
      </div>

      {/* Tab Navigation */}
      <div className="flex flex-wrap gap-1 border-b border-slate-200 pb-2">
        {TABS.map((t) => {
          const Icon = t.icon;
          const active = activeTab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => setActiveTab(t.id)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
                active
                  ? "bg-slate-900 text-white"
                  : "text-slate-600 hover:text-slate-900 hover:bg-slate-100"
              }`}
            >
              <Icon className="h-3.5 w-3.5" />
              {t.label}
            </button>
          );
        })}
      </div>

      {/* TAB 1: OVERVIEW */}
      {activeTab === "overview" && (
        <div className="space-y-5">
          <div className="rounded-2xl border border-slate-200 bg-white p-6">
            <h3 className="text-sm font-semibold text-slate-900 mb-2">Executive Summary</h3>
            <p className="text-sm text-slate-700 leading-relaxed">
              {s.executive_summary || report.markdown_report.slice(0, 900)}
            </p>
          </div>

          <div className="grid md:grid-cols-2 gap-4">
            <div className="rounded-2xl border border-slate-200 bg-white p-5">
              <h3 className="text-sm font-semibold text-slate-900 mb-3">Key Takeaways</h3>
              {s.key_takeaways.length ? (
                <ul className="space-y-2 text-sm text-slate-700 list-disc pl-5">
                  {s.key_takeaways.map((k, i) => (
                    <li key={i}>{k}</li>
                  ))}
                </ul>
              ) : (
                <p className="text-xs text-slate-500">See Full Report tab for detailed findings.</p>
              )}
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-5">
              <h3 className="text-sm font-semibold text-slate-900 mb-3">
                Strategic Recommendations
              </h3>
              {s.strategic_recommendations.length ? (
                <ol className="space-y-2 text-sm text-slate-700 list-decimal pl-5">
                  {s.strategic_recommendations.map((rec, i) => (
                    <li key={i}>{rec}</li>
                  ))}
                </ol>
              ) : (
                <p className="text-xs text-slate-500">
                  Enable the Strategy & GTM specialist to populate action items.
                </p>
              )}
            </div>
          </div>
        </div>
      )}

      {/* TAB 2: MARKET SIZING */}
      {activeTab === "sizing" && (
        <div className="space-y-5">
          <div className="grid lg:grid-cols-2 gap-4">
            <div className="rounded-2xl border border-slate-200 bg-white p-5">
              <h3 className="text-sm font-semibold text-slate-900 mb-2">
                TAM / SAM / SOM Opportunity ($B)
              </h3>
              <TamSamSomChart sizing={ms} />
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-5">
              <h3 className="text-sm font-semibold text-slate-900 mb-2">
                Projected Growth Trajectory ($B)
              </h3>
              <ForecastAreaChart sizing={ms} />
            </div>
          </div>

          <div className="grid lg:grid-cols-2 gap-4">
            <div className="rounded-2xl border border-slate-200 bg-white p-5">
              <h3 className="text-sm font-semibold text-slate-900 mb-2">
                Regional Market Share Breakdown
              </h3>
              <RegionalDonutChart sizing={ms} />
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-5 space-y-4">
              <div>
                <h4 className="text-sm font-semibold text-emerald-700 mb-2">Key Growth Drivers</h4>
                <ul className="space-y-1.5 text-sm text-slate-700 list-disc pl-5">
                  {ms.key_drivers.map((d, i) => (
                    <li key={i}>{d}</li>
                  ))}
                </ul>
              </div>
              <div>
                <h4 className="text-sm font-semibold text-amber-700 mb-2">Major Challenges</h4>
                <ul className="space-y-1.5 text-sm text-slate-700 list-disc pl-5">
                  {ms.major_challenges.map((c, i) => (
                    <li key={i}>{c}</li>
                  ))}
                </ul>
              </div>
              {ms.methodology_notes && (
                <p className="text-xs text-slate-500 pt-2 border-t border-slate-100">
                  Methodology: {ms.methodology_notes}
                </p>
              )}
            </div>
          </div>
        </div>
      )}

      {/* TAB 3: COMPETITIVE & SWOT */}
      {activeTab === "competitive" && (
        <div className="space-y-5">
          <div className="rounded-2xl border border-slate-200 bg-white p-5">
            <h3 className="text-sm font-semibold text-slate-900 mb-2">Competitor Benchmark</h3>
            <CompetitorBenchmarkChart competitors={s.competitors} />
          </div>

          {s.competitors.length > 0 && (
            <div className="rounded-2xl border border-slate-200 bg-white p-5 overflow-x-auto">
              <h3 className="text-sm font-semibold text-slate-900 mb-3">
                Competitor Intelligence Matrix
              </h3>
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-4">Competitor</th>
                    <th className="py-2 pr-4">Category</th>
                    <th className="py-2 pr-4">Threat</th>
                    <th className="py-2 pr-4">Mkt Cap ($B)</th>
                    <th className="py-2 pr-4">Revenue ($B)</th>
                    <th className="py-2 pr-4">Rating</th>
                    <th className="py-2 pr-4">Positioning</th>
                    <th className="py-2">Source</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-slate-700">
                  {s.competitors.map((c) => (
                    <tr key={c.name}>
                      <td className="py-2.5 pr-4 font-semibold text-slate-900">{c.name}</td>
                      <td className="py-2.5 pr-4">{c.category}</td>
                      <td className="py-2.5 pr-4">{c.threat_score}/10</td>
                      <td className="py-2.5 pr-4">{c.market_cap_billions ?? "—"}</td>
                      <td className="py-2.5 pr-4">{c.revenue_billions ?? "—"}</td>
                      <td className="py-2.5 pr-4">{c.rating != null ? `${c.rating}/5` : "—"}</td>
                      <td className="py-2.5 pr-4">{c.positioning}</td>
                      <td className="py-2.5 text-slate-500">{c.data_source}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {/* 2x2 SWOT Grid */}
          <div className="grid md:grid-cols-2 gap-4">
            {[
              { title: "Strengths", items: s.swot.strengths, border: "border-t-emerald-600" },
              { title: "Weaknesses", items: s.swot.weaknesses, border: "border-t-amber-600" },
              { title: "Opportunities", items: s.swot.opportunities, border: "border-t-blue-600" },
              { title: "Threats", items: s.swot.threats, border: "border-t-red-600" },
            ].map((quad) => (
              <div
                key={quad.title}
                className={`rounded-2xl border border-slate-200 border-t-4 ${quad.border} bg-white p-5`}
              >
                <h4 className="text-sm font-semibold text-slate-900 mb-2.5">{quad.title}</h4>
                <ul className="space-y-1.5 text-sm text-slate-700 list-disc pl-5">
                  {quad.items.length ? quad.items.map((x, i) => <li key={i}>{x}</li>) : <li>N/A</li>}
                </ul>
              </div>
            ))}
          </div>

          {/* Porter's Five Forces */}
          <div className="grid lg:grid-cols-2 gap-4 rounded-2xl border border-slate-200 bg-white p-5">
            <div>
              <h3 className="text-sm font-semibold text-slate-900 mb-2">Porter&apos;s Five Forces</h3>
              <PortersRadarChart forces={s.porters_five_forces} />
            </div>
            <div className="space-y-3 self-center">
              {[
                { label: "Competitive Rivalry", f: s.porters_five_forces.competitive_rivalry },
                { label: "Supplier Power", f: s.porters_five_forces.supplier_power },
                { label: "Buyer Power", f: s.porters_five_forces.buyer_power },
                { label: "Threat of Substitution", f: s.porters_five_forces.threat_of_substitution },
                { label: "Threat of New Entry", f: s.porters_five_forces.threat_of_new_entry },
              ].map((row) => (
                <div key={row.label} className="text-sm">
                  <span className="font-semibold text-slate-900">
                    {row.label} ({row.f.score}/5):
                  </span>{" "}
                  <span className="text-slate-600">{row.f.rationale || "N/A"}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      {/* TAB 4: CONSUMER & TRENDS */}
      {activeTab === "consumer" && (
        <div className="space-y-5">
          <div className="grid lg:grid-cols-2 gap-4">
            <div className="rounded-2xl border border-slate-200 bg-white p-5">
              <h3 className="text-sm font-semibold text-slate-900 mb-2">
                Consumer Sentiment Distribution
              </h3>
              <SentimentDonutChart sentiment={sent} />
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-5 grid sm:grid-cols-2 gap-4">
              <div>
                <h4 className="text-sm font-semibold text-emerald-700 mb-2">Positive Drivers</h4>
                <ul className="space-y-1.5 text-sm text-slate-700 list-disc pl-5">
                  {sent.positive_themes.map((t, i) => (
                    <li key={i}>{t}</li>
                  ))}
                </ul>
              </div>
              <div>
                <h4 className="text-sm font-semibold text-red-700 mb-2">Pain Points</h4>
                <ul className="space-y-1.5 text-sm text-slate-700 list-disc pl-5">
                  {sent.negative_themes.map((t, i) => (
                    <li key={i}>{t}</li>
                  ))}
                </ul>
              </div>
              {sent.buyer_personas.length > 0 && (
                <div className="sm:col-span-2 pt-3 border-t border-slate-100 text-xs text-slate-600">
                  <span className="font-semibold text-slate-900">Buyer Personas:</span>{" "}
                  {sent.buyer_personas.join(" · ")}
                </div>
              )}
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-5 space-y-3">
            <h3 className="text-sm font-semibold text-slate-900">Emerging Market Trends</h3>
            {s.trends.length ? (
              <div className="grid md:grid-cols-2 gap-3">
                {s.trends.map((tr, i) => (
                  <div
                    key={i}
                    className="rounded-xl border border-slate-200 bg-slate-50/60 p-4 space-y-1.5"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <h4 className="text-sm font-semibold text-slate-900">{tr.title}</h4>
                      <span className="rounded-full bg-slate-200/80 px-2.5 py-0.5 text-[11px] font-medium text-slate-700 shrink-0">
                        {tr.impact_level} · {tr.timeframe}
                      </span>
                    </div>
                    <p className="text-xs text-slate-600 leading-relaxed">{tr.description}</p>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-xs text-slate-500">No structured trends extracted.</p>
            )}
          </div>
        </div>
      )}

      {/* TAB 5: GO-TO-MARKET */}
      {activeTab === "gtm" && (
        <div className="space-y-5">
          <div className="grid md:grid-cols-2 gap-4">
            <div className="rounded-2xl border border-slate-200 bg-white p-5 space-y-3">
              <h3 className="text-sm font-semibold text-slate-900">Positioning & Pricing</h3>
              <p className="text-sm text-slate-700">
                <strong className="text-slate-900">Value Proposition:</strong>{" "}
                {s.gtm_strategy.value_proposition || "N/A"}
              </p>
              <p className="text-sm text-slate-700">
                <strong className="text-slate-900">Pricing Model:</strong>{" "}
                {s.gtm_strategy.pricing_model || "N/A"}
              </p>
              <div>
                <p className="text-xs font-semibold uppercase tracking-wider text-slate-500 mb-1.5">
                  Target Segments (ICP)
                </p>
                <ul className="space-y-1 text-sm text-slate-700 list-disc pl-5">
                  {s.gtm_strategy.target_segments.map((seg, i) => (
                    <li key={i}>{seg}</li>
                  ))}
                </ul>
              </div>
            </div>

            <div className="rounded-2xl border border-slate-200 bg-white p-5">
              <h3 className="text-sm font-semibold text-slate-900 mb-2.5">Acquisition Channels</h3>
              <ul className="space-y-1.5 text-sm text-slate-700 list-disc pl-5">
                {s.gtm_strategy.acquisition_channels.map((ch, i) => (
                  <li key={i}>{ch}</li>
                ))}
              </ul>
            </div>
          </div>

          {s.gtm_strategy.roadmap.length > 0 && (
            <div className="grid md:grid-cols-3 gap-4">
              {s.gtm_strategy.roadmap.map((ph, i) => (
                <div key={i} className="rounded-2xl border border-slate-200 bg-white p-5">
                  <h4 className="text-sm font-semibold text-slate-900">{ph.phase}</h4>
                  <p className="text-xs text-slate-500 mb-3">{ph.timeline}</p>
                  <ul className="space-y-1 text-xs text-slate-700 list-disc pl-4 mb-3">
                    {ph.objectives.map((o, idx) => (
                      <li key={idx}>{o}</li>
                    ))}
                  </ul>
                  {ph.kpis.length > 0 && (
                    <p className="text-xs text-emerald-700 border-t border-slate-100 pt-2">
                      <strong>KPIs:</strong> {ph.kpis.join(", ")}
                    </p>
                  )}
                </div>
              ))}
            </div>
          )}

          {s.gtm_strategy.risks.length > 0 && (
            <div className="rounded-2xl border border-slate-200 bg-white p-5 overflow-x-auto">
              <h3 className="text-sm font-semibold text-slate-900 mb-3">
                Risk & Mitigation Matrix
              </h3>
              <table className="w-full text-left text-xs">
                <thead>
                  <tr className="border-b border-slate-200 text-slate-500">
                    <th className="py-2 pr-4">Risk</th>
                    <th className="py-2 pr-4">Severity</th>
                    <th className="py-2">Mitigation</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 text-slate-700">
                  {s.gtm_strategy.risks.map((r, i) => (
                    <tr key={i}>
                      <td className="py-2 pr-4 font-medium text-slate-900">{r.risk}</td>
                      <td className="py-2 pr-4">{r.severity}</td>
                      <td className="py-2">{r.mitigation}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      )}

      {/* TAB 6: FULL REPORT */}
      {activeTab === "report" && (
        <div className="rounded-2xl border border-slate-200 bg-white p-6 md:p-8 report-prose">
          <ReactMarkdown remarkPlugins={[remarkGfm]}>{report.markdown_report}</ReactMarkdown>
        </div>
      )}

      {/* TAB 7: SOURCES & TELEMETRY */}
      {activeTab === "sources" && (
        <div className="space-y-5">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-3">
            <div className="rounded-2xl border border-slate-200 bg-white p-4">
              <p className="text-xs text-slate-500">Total Tokens</p>
              <p className="text-xl font-semibold text-slate-900">
                {tel.total_tokens.toLocaleString()}
              </p>
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-4">
              <p className="text-xs text-slate-500">Prompt / Completion</p>
              <p className="text-xl font-semibold text-slate-900">
                {tel.prompt_tokens.toLocaleString()} / {tel.completion_tokens.toLocaleString()}
              </p>
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-4">
              <p className="text-xs text-slate-500">Estimated Cost</p>
              <p className="text-xl font-semibold text-emerald-700">
                ${tel.estimated_cost_usd.toFixed(4)}
              </p>
            </div>
            <div className="rounded-2xl border border-slate-200 bg-white p-4">
              <p className="text-xs text-slate-500">Duration</p>
              <p className="text-xl font-semibold text-slate-900">{tel.duration_seconds}s</p>
            </div>
          </div>

          <div className="rounded-2xl border border-slate-200 bg-white p-5 space-y-3">
            <h3 className="text-sm font-semibold text-slate-900">Data Sources & Provenance</h3>
            {report.citations.length ? (
              <div className="space-y-2.5">
                {report.citations.map((c, idx) => (
                  <div
                    key={idx}
                    className="rounded-xl border border-slate-200 bg-slate-50/60 p-3 text-xs"
                  >
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className={`rounded-full px-2 py-0.5 text-[10px] font-semibold border ${
                          c.is_live_data
                            ? "bg-emerald-50 text-emerald-700 border-emerald-200"
                            : "bg-amber-50 text-amber-700 border-amber-200"
                        }`}
                      >
                        {c.is_live_data ? "LIVE API" : "AI SYNTHESIS"}
                      </span>
                      <span className="font-semibold text-slate-900">{c.title}</span>
                      <code className="text-slate-500">({c.provider})</code>
                      {c.url && (
                        <a
                          href={c.url}
                          target="_blank"
                          rel="noopener noreferrer"
                          className="inline-flex items-center gap-1 text-blue-600 hover:underline ml-auto"
                        >
                          Source <ExternalLink className="h-3 w-3" />
                        </a>
                      )}
                    </div>
                    {c.snippet && <p className="text-slate-600 mt-1.5">{c.snippet}</p>}
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-xs text-slate-500">No external citations recorded.</p>
            )}
          </div>
        </div>
      )}

      {/* TAB 8: FOLLOW-UP ANALYST CHAT */}
      {activeTab === "chat" && (
        <div className="rounded-2xl border border-slate-200 bg-white p-5 space-y-4">
          <div className="flex items-center gap-2">
            <Bot className="h-4 w-4 text-slate-700" />
            <h3 className="text-sm font-semibold text-slate-900">Interactive Follow-Up Analyst</h3>
          </div>

          <div className="space-y-3 max-h-96 overflow-y-auto pr-1">
            {report.chat_history.length === 0 ? (
              <p className="text-xs text-slate-500">
                Ask any follow-up question grounded in this research report (e.g., pricing tiers,
                risks, competitor differentiation).
              </p>
            ) : (
              report.chat_history.map((m, i) => (
                <div
                  key={i}
                  className={`rounded-xl p-3.5 text-sm ${
                    m.role === "user"
                      ? "bg-slate-900 text-white ml-8"
                      : "bg-slate-50 border border-slate-200 mr-8 text-slate-800 report-prose"
                  }`}
                >
                  <p
                    className={`text-[10px] uppercase tracking-wider mb-1 ${
                      m.role === "user" ? "text-slate-300" : "text-slate-400"
                    }`}
                  >
                    {m.role}
                  </p>
                  <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown>
                </div>
              ))
            )}
          </div>

          <form onSubmit={handleChatSubmit} className="flex gap-2">
            <input
              type="text"
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder="Ask a follow-up question about this market research..."
              className="flex-1 rounded-xl bg-slate-50 border border-slate-200 px-3.5 py-2.5 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:bg-white focus:border-slate-400"
            />
            <button
              type="submit"
              disabled={asking || !question.trim()}
              className="inline-flex items-center gap-1.5 rounded-xl bg-slate-900 hover:bg-slate-800 disabled:opacity-50 px-4 py-2.5 text-sm font-medium text-white transition"
            >
              <Send className="h-4 w-4" />
              {asking ? "Thinking..." : "Ask"}
            </button>
          </form>
        </div>
      )}
    </div>
  );
}
