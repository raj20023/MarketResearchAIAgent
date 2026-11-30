import { useState } from "react";
import { ArrowUpRight, Search, Star, Trash2 } from "lucide-react";
import type { ReportSummary } from "../types";

interface LibraryViewProps {
  reports: ReportSummary[];
  search: string;
  onSearchChange: (q: string) => void;
  onOpenReport: (id: string) => void;
  onToggleStar: (id: string) => void;
  onDeleteReport: (id: string) => void;
}

export function LibraryView({
  reports,
  search,
  onSearchChange,
  onOpenReport,
  onToggleStar,
  onDeleteReport,
}: LibraryViewProps) {
  const [starredOnly, setStarredOnly] = useState(false);

  const visible = starredOnly ? reports.filter((r) => Boolean(r.starred)) : reports;

  return (
    <div className="space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-slate-900">Report Library</h1>
          <p className="text-xs text-slate-500 mt-0.5">
            Browse, search, bookmark, and reopen your saved market research briefs.
          </p>
        </div>

        <div className="flex items-center gap-2">
          <div className="relative">
            <Search className="h-3.5 w-3.5 text-slate-400 absolute left-3 top-2.5" />
            <input
              type="text"
              value={search}
              onChange={(e) => onSearchChange(e.target.value)}
              placeholder="Search briefs..."
              className="rounded-lg border border-slate-200 bg-white pl-8 pr-3 py-1.5 text-xs text-slate-800 placeholder:text-slate-400 focus:outline-none focus:border-slate-400"
            />
          </div>

          <button
            type="button"
            onClick={() => setStarredOnly((v) => !v)}
            className={`inline-flex items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
              starredOnly
                ? "border-amber-300 bg-amber-50 text-amber-800"
                : "border-slate-200 bg-white text-slate-600 hover:bg-slate-50"
            }`}
          >
            <Star className={`h-3.5 w-3.5 ${starredOnly ? "fill-amber-400 text-amber-500" : ""}`} />
            Starred
          </button>
        </div>
      </div>

      {visible.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-slate-300 bg-white p-10 text-center">
          <p className="text-sm font-medium text-slate-700">No matching research reports found</p>
          <p className="text-xs text-slate-500 mt-1">
            Run a new analysis in Research Studio or clear your search filter.
          </p>
        </div>
      ) : (
        <div className="grid md:grid-cols-2 gap-4">
          {visible.map((rep) => (
            <div
              key={rep.id}
              className="rounded-2xl border border-slate-200 bg-white p-5 hover:border-slate-300 transition flex flex-col justify-between gap-4"
            >
              <div>
                <div className="flex items-start justify-between gap-2">
                  <button
                    type="button"
                    onClick={() => onOpenReport(rep.id)}
                    className="text-left group"
                  >
                    <h3 className="text-sm font-semibold text-slate-900 group-hover:text-blue-700 flex items-center gap-1">
                      {rep.title}
                      <ArrowUpRight className="h-3.5 w-3.5 text-slate-400 shrink-0" />
                    </h3>
                  </button>
                  <div className="flex items-center gap-1 shrink-0">
                    <button
                      type="button"
                      onClick={() => onToggleStar(rep.id)}
                      className="p-1.5 rounded-md text-slate-400 hover:text-amber-500 hover:bg-amber-50 transition"
                    >
                      <Star
                        className={`h-4 w-4 ${
                          rep.starred ? "fill-amber-400 text-amber-500" : ""
                        }`}
                      />
                    </button>
                    <button
                      type="button"
                      onClick={() => onDeleteReport(rep.id)}
                      className="p-1.5 rounded-md text-slate-400 hover:text-red-600 hover:bg-red-50 transition"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                </div>
                <p className="text-xs text-slate-600 mt-2 line-clamp-2">{rep.query}</p>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-2 pt-3 border-t border-slate-100 text-[11px] text-slate-500">
                <span>
                  {rep.location || "Global"} · {rep.industry} · {rep.depth}
                </span>
                <span className="font-mono text-slate-400">{rep.model}</span>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}

