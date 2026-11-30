import { useCallback, useEffect, useState } from "react";
import {
  askFollowup,
  deleteReport,
  fetchHealth,
  getMe,
  getReport,
  listReports,
  logoutUser,
  saveOpenAiKey,
  streamResearch,
  toggleStar,
} from "./api";
import { AuthPage } from "./components/AuthPage";
import { CompareView } from "./components/CompareView";
import { LibraryView } from "./components/LibraryView";
import { LiveProgress, type ProgressStepItem } from "./components/LiveProgress";
import { ReportDashboard } from "./components/ReportDashboard";
import { ResearchComposer } from "./components/ResearchComposer";
import { SettingsView } from "./components/SettingsView";
import { Sidebar, type WorkspaceView } from "./components/Sidebar";
import type {
  HealthResponse,
  ReportSummary,
  ResearchConfig,
  ResearchReport,
  UserProfile,
} from "./types";

const DEFAULT_CONFIG: ResearchConfig = {
  query: "",
  location: "",
  industry: "Auto-Detect / General",
  depth: "Standard",
  model: "gpt-4o",
  business_stage: "General Market Research",
  currency: "USD ($)",
  use_competitive: true,
  use_trends: true,
  use_consumer: true,
  use_market_size: true,
  use_strategy_gtm: true,
};

export default function App() {
  const [authChecked, setAuthChecked] = useState(false);
  const [user, setUser] = useState<UserProfile | null>(null);

  const [activeView, setActiveView] = useState<WorkspaceView>("research");
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [config, setConfig] = useState<ResearchConfig>(DEFAULT_CONFIG);
  const [reports, setReports] = useState<ReportSummary[]>([]);
  const [historySearch, setHistorySearch] = useState("");
  const [activeReport, setActiveReport] = useState<ResearchReport | null>(null);

  const [running, setRunning] = useState(false);
  const [steps, setSteps] = useState<ProgressStepItem[]>([]);
  const [elapsed, setElapsed] = useState(0);
  const [errorMsg, setErrorMsg] = useState("");

  useEffect(() => {
    void getMe()
      .then((res) => setUser(res.user))
      .catch(() => setUser(null))
      .finally(() => setAuthChecked(true));
  }, []);

  const refreshMetadata = useCallback(async () => {
    try {
      const h = await fetchHealth();
      setHealth(h);
      setConfig((prev) => ({
        ...prev,
        model: prev.model || h.options.default_model,
      }));
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to reach API.");
    }
  }, []);

  const refreshReports = useCallback(
    async (search = historySearch) => {
      if (!user) return;
      try {
        const list = await listReports(search);
        setReports(list);
      } catch {
        // ignore
      }
    },
    [user, historySearch]
  );

  useEffect(() => {
    if (!user) return;
    void refreshMetadata();
    void refreshReports("");
  }, [user, refreshMetadata, refreshReports]);

  useEffect(() => {
    if (!user) return;
    const t = setTimeout(() => {
      void refreshReports(historySearch);
    }, 200);
    return () => clearTimeout(t);
  }, [user, historySearch, refreshReports]);

  useEffect(() => {
    if (!running) return;
    const start = performance.now();
    const id = setInterval(() => {
      setElapsed((performance.now() - start) / 1000);
    }, 100);
    return () => clearInterval(id);
  }, [running]);

  const updateConfig = (patch: Partial<ResearchConfig>) => {
    setConfig((prev) => ({ ...prev, ...patch }));
  };

  const handleRunResearch = async () => {
    if (!config.query.trim() || running) return;
    setErrorMsg("");
    setRunning(true);
    setSteps([]);
    setElapsed(0);
    setActiveView("research");

    try {
      const result = await streamResearch(config, (ev) => {
        if (ev.type === "progress" && ev.agent_name) {
          setSteps((prev) => [
            ...prev,
            {
              agent_name: ev.agent_name!,
              status: ev.status ?? "running",
              detail: ev.detail ?? "",
            },
          ]);
        }
      });
      setActiveReport(result);
      await refreshReports(historySearch);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Research run failed.");
    } finally {
      setRunning(false);
    }
  };

  const handleSelectReport = async (id: string) => {
    try {
      const loaded = await getReport(id);
      setActiveReport(loaded);
      setActiveView("research");
      setErrorMsg("");
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to load report.");
    }
  };

  const handleToggleStar = async (id: string) => {
    await toggleStar(id);
    await refreshReports(historySearch);
  };

  const handleDeleteReport = async (id: string) => {
    await deleteReport(id);
    if (activeReport?.id === id) {
      setActiveReport(null);
    }
    await refreshReports(historySearch);
  };

  const handleFollowup = async (question: string) => {
    if (!activeReport) return;
    const res = await askFollowup(activeReport.id, question);
    setActiveReport({ ...activeReport, chat_history: res.chat_history });
  };

  const handleSaveApiKey = async (key: string) => {
    await saveOpenAiKey(key);
    await refreshMetadata();
  };

  const handleLogout = async () => {
    await logoutUser();
    setUser(null);
    setActiveReport(null);
    setReports([]);
  };

  if (!authChecked) {
    return (
      <div className="min-h-screen bg-slate-50 flex items-center justify-center text-xs text-slate-500">
        Loading workspace...
      </div>
    );
  }

  if (!user) {
    return <AuthPage onAuthenticated={(u) => setUser(u)} />;
  }

  return (
    <div className="min-h-screen flex flex-col lg:flex-row bg-slate-50 text-slate-900">
      <Sidebar
        user={user}
        activeView={activeView}
        onSelectView={setActiveView}
        collapsed={sidebarCollapsed}
        onToggleCollapse={() => setSidebarCollapsed((v) => !v)}
        recentReports={reports}
        activeReportId={activeReport?.id}
        onSelectReport={handleSelectReport}
        onNewResearch={() => {
          setActiveReport(null);
          setActiveView("research");
          setErrorMsg("");
        }}
        onLogout={handleLogout}
      />

      <main className="flex-1 min-w-0 px-5 py-6 md:px-10 md:py-8 max-w-6xl mx-auto w-full space-y-6">
        {errorMsg && (
          <div className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-xs text-red-700">
            {errorMsg}
          </div>
        )}

        {activeView === "research" && (
          <div className="space-y-6">
            <div>
              <h1 className="text-xl font-semibold text-slate-900">Research Studio</h1>
              <p className="text-xs text-slate-500 mt-0.5">
                Configure your research objective and synthesize live market intelligence.
              </p>
            </div>

            <ResearchComposer
              health={health}
              config={config}
              onChangeConfig={updateConfig}
              running={running}
              hasActiveReport={activeReport !== null}
              onRun={handleRunResearch}
              onClear={() => {
                setActiveReport(null);
                setErrorMsg("");
              }}
              onOpenSettings={() => setActiveView("settings")}
            />

            {running && <LiveProgress steps={steps} elapsedSeconds={elapsed} />}

            {activeReport && !running && (
              <ReportDashboard report={activeReport} onAskFollowup={handleFollowup} />
            )}
          </div>
        )}

        {activeView === "library" && (
          <LibraryView
            reports={reports}
            search={historySearch}
            onSearchChange={setHistorySearch}
            onOpenReport={handleSelectReport}
            onToggleStar={handleToggleStar}
            onDeleteReport={handleDeleteReport}
          />
        )}

        {activeView === "compare" && <CompareView reports={reports} />}

        {activeView === "settings" && (
          <SettingsView health={health} onSaveApiKey={handleSaveApiKey} />
        )}
      </main>
    </div>
  );
}
