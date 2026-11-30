import { useEffect, useState } from "react";
import { getReport } from "../api";
import type { ReportSummary, ResearchReport } from "../types";

interface CompareViewProps {
  reports: ReportSummary[];
}

export function CompareView({ reports }: CompareViewProps) {
  const [aId, setAId] = useState(reports[0]?.id ?? "");
  const [bId, setBId] = useState(reports[1]?.id ?? "");
  const [loaded, setLoaded] = useState<[ResearchReport | null, ResearchReport | null]>([
    null,
    null,
  ]);

  useEffect(() => {
    if (!aId || !bId || aId === bId) {
      setLoaded([null, null]);
      return;
    }
    void Promise.all([getReport(aId), getReport(bId)]).then(([a, b]) => setLoaded([a, b]));
  }, [aId, bId]);

  if (reports.length < 2) {
    return (
      <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center">
        <p className="text-sm font-medium text-slate-800">
          Generate at least two research briefs to compare them side by side
        </p>
        <p className="text-xs text-slate-500 mt-1">
          Once you have two or more saved briefs, you can benchmark TAM, CAGR, sentiment, and
          competitive intensity here.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-5">
      <div>
        <h1 className="text-xl font-semibold text-slate-900">Compare Research Briefs</h1>
        <p className="text-xs text-slate-500 mt-0.5">
          Benchmark quantitative sizing, sentiment, and competitive metrics across two briefs.
        </p>
      </div>

      <div className="rounded-2xl border border-slate-200 bg-white p-5 space-y-5">
        <div className="grid sm:grid-cols-2 gap-3">
          <div>
            <label className="block text-xs font-medium text-slate-500 mb-1">Brief A</label>
            <select
              value={aId}
              onChange={(e) => setAId(e.target.value)}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900"
            >
              {reports.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.title} ({r.id})
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="block text-xs font-medium text-slate-500 mb-1">Brief B</label>
            <select
              value={bId}
              onChange={(e) => setBId(e.target.value)}
              className="w-full rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs text-slate-900"
            >
              {reports.map((r) => (
                <option key={r.id} value={r.id}>
                  {r.title} ({r.id})
                </option>
              ))}
            </select>
          </div>
        </div>

        {aId === bId ? (
          <p className="text-xs text-slate-500">Select two distinct briefs to compare.</p>
        ) : (
          loaded[0] &&
          loaded[1] && (
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500">
                  <th className="py-2.5 pr-4">Metric</th>
                  <th className="py-2.5 pr-4">{loaded[0].structured.report_title}</th>
                  <th className="py-2.5">{loaded[1].structured.report_title}</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 text-slate-800">
                <tr>
                  <td className="py-2.5 pr-4 font-medium text-slate-500">TAM ($B)</td>
                  <td className="py-2.5 pr-4">
                    {loaded[0].structured.market_sizing.tam_billions ?? "N/A"}
                  </td>
                  <td className="py-2.5">
                    {loaded[1].structured.market_sizing.tam_billions ?? "N/A"}
                  </td>
                </tr>
                <tr>
                  <td className="py-2.5 pr-4 font-medium text-slate-500">SAM ($B)</td>
                  <td className="py-2.5 pr-4">
                    {loaded[0].structured.market_sizing.sam_billions ?? "N/A"}
                  </td>
                  <td className="py-2.5">
                    {loaded[1].structured.market_sizing.sam_billions ?? "N/A"}
                  </td>
                </tr>
                <tr>
                  <td className="py-2.5 pr-4 font-medium text-slate-500">CAGR (%)</td>
                  <td className="py-2.5 pr-4">
                    {loaded[0].structured.market_sizing.cagr_pct ?? "N/A"}
                  </td>
                  <td className="py-2.5">
                    {loaded[1].structured.market_sizing.cagr_pct ?? "N/A"}
                  </td>
                </tr>
                <tr>
                  <td className="py-2.5 pr-4 font-medium text-slate-500">Positive Sentiment</td>
                  <td className="py-2.5 pr-4">
                    {loaded[0].structured.sentiment.positive_pct}%
                  </td>
                  <td className="py-2.5">{loaded[1].structured.sentiment.positive_pct}%</td>
                </tr>
                <tr>
                  <td className="py-2.5 pr-4 font-medium text-slate-500">Competitors Tracked</td>
                  <td className="py-2.5 pr-4">{loaded[0].structured.competitors.length}</td>
                  <td className="py-2.5">{loaded[1].structured.competitors.length}</td>
                </tr>
              </tbody>
            </table>
          )
        )}
      </div>
    </div>
  );
}

