import { CheckCircle2, Clock, Loader2 } from "lucide-react";

export interface ProgressStepItem {
  agent_name: string;
  status: string;
  detail: string;
}

interface LiveProgressProps {
  steps: ProgressStepItem[];
  elapsedSeconds: number;
}

export function LiveProgress({ steps, elapsedSeconds }: LiveProgressProps) {
  return (
    <div className="rounded-2xl border border-slate-200 bg-white p-5 shadow-xs">
      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-2.5">
          <Loader2 className="h-4 w-4 text-blue-600 animate-spin" />
          <div>
            <h3 className="text-sm font-semibold text-slate-900">
              Executing Multi-Agent Research Pipeline
            </h3>
            <p className="text-xs text-slate-500">
              Live progress streamed from specialist analysts
            </p>
          </div>
        </div>
        <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 border border-slate-200 px-3 py-1 text-xs font-mono text-slate-700">
          <Clock className="h-3 w-3 text-slate-500" />
          {elapsedSeconds.toFixed(1)}s
        </span>
      </div>

      <div className="space-y-2 max-h-60 overflow-y-auto pr-1">
        {steps.map((step, idx) => {
          const isDone = step.status === "completed";
          const label = step.agent_name.replace(/_/g, " ");
          return (
            <div
              key={`${step.agent_name}-${idx}`}
              className="flex items-start gap-2.5 rounded-xl bg-slate-50 border border-slate-200/80 px-3 py-2 text-xs"
            >
              {isDone ? (
                <CheckCircle2 className="h-4 w-4 text-emerald-600 shrink-0 mt-0.5" />
              ) : (
                <Clock className="h-4 w-4 text-blue-600 shrink-0 mt-0.5" />
              )}
              <div className="min-w-0 flex-1">
                <span className="font-semibold capitalize text-slate-900">{label}</span>{" "}
                <span className="text-slate-500">({step.status})</span>
                <p className="text-slate-600 truncate mt-0.5">{step.detail}</p>
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
