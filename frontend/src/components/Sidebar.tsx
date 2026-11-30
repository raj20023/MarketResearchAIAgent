import {
  BarChart3,
  ChevronLeft,
  ChevronRight,
  FolderKanban,
  LogOut,
  PlusCircle,
  Scale,
  Settings,
  Star,
} from "lucide-react";
import type { ReportSummary, UserProfile } from "../types";

export type WorkspaceView = "research" | "library" | "compare" | "settings";

interface SidebarProps {
  user: UserProfile;
  activeView: WorkspaceView;
  onSelectView: (view: WorkspaceView) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  recentReports: ReportSummary[];
  activeReportId?: string;
  onSelectReport: (id: string) => void;
  onNewResearch: () => void;
  onLogout: () => void;
}

function getInitials(name: string): string {
  const parts = name.trim().split(/\s+/);
  if (parts.length >= 2) {
    return `${parts[0][0]}${parts[1][0]}`.toUpperCase();
  }
  return name.slice(0, 2).toUpperCase() || "AN";
}

export function Sidebar({
  user,
  activeView,
  onSelectView,
  collapsed,
  onToggleCollapse,
  recentReports,
  activeReportId,
  onSelectReport,
  onNewResearch,
  onLogout,
}: SidebarProps) {
  const navItems: Array<{
    id: WorkspaceView;
    label: string;
    icon: typeof PlusCircle;
    badge?: number;
  }> = [
    { id: "research", label: "Research Studio", icon: PlusCircle },
    { id: "library", label: "Report Library", icon: FolderKanban, badge: recentReports.length },
    { id: "compare", label: "Compare Briefs", icon: Scale },
    { id: "settings", label: "Settings & APIs", icon: Settings },
  ];

  return (
    <aside
      className={`shrink-0 bg-white border-b lg:border-b-0 lg:border-r border-slate-200 flex flex-col justify-between transition-all duration-200 lg:h-screen lg:sticky lg:top-0 ${
        collapsed ? "lg:w-[76px]" : "lg:w-[272px]"
      }`}
    >
      {/* Top Section */}
      <div className="flex flex-col min-h-0 flex-1">
        {/* Brand Header */}
        <div className="h-16 px-4 border-b border-slate-200 flex items-center justify-between gap-2">
          <button
            type="button"
            onClick={onNewResearch}
            className="flex items-center gap-2.5 min-w-0 text-left"
          >
            <div className="h-8 w-8 rounded-lg bg-slate-900 text-white flex items-center justify-center shrink-0">
              <BarChart3 className="h-4 w-4" />
            </div>
            {!collapsed && (
              <div className="min-w-0">
                <p className="text-sm font-semibold text-slate-900 truncate">
                  Market Intelligence
                </p>
                <p className="text-[11px] text-slate-500 truncate">Research Workspace</p>
              </div>
            )}
          </button>

          <button
            type="button"
            onClick={onToggleCollapse}
            title={collapsed ? "Expand sidebar" : "Collapse sidebar"}
            className="hidden lg:inline-flex h-7 w-7 items-center justify-center rounded-md text-slate-400 hover:text-slate-700 hover:bg-slate-100 transition"
          >
            {collapsed ? <ChevronRight className="h-4 w-4" /> : <ChevronLeft className="h-4 w-4" />}
          </button>
        </div>

        {/* Primary CTA */}
        <div className="p-3">
          <button
            type="button"
            onClick={onNewResearch}
            className={`w-full inline-flex items-center justify-center gap-2 rounded-lg bg-slate-900 hover:bg-slate-800 text-white text-xs font-medium py-2.5 transition ${
              collapsed ? "px-2" : "px-3"
            }`}
            title="Start New Research"
          >
            <PlusCircle className="h-4 w-4 shrink-0" />
            {!collapsed && <span>New Research Brief</span>}
          </button>
        </div>

        {/* Navigation Links */}
        <nav className="px-3 space-y-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            const active = activeView === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => onSelectView(item.id)}
                title={collapsed ? item.label : undefined}
                className={`w-full flex items-center justify-between rounded-lg px-3 py-2 text-xs font-medium transition ${
                  active
                    ? "bg-slate-100 text-slate-900"
                    : "text-slate-600 hover:bg-slate-50 hover:text-slate-900"
                }`}
              >
                <span className="flex items-center gap-2.5 min-w-0">
                  <Icon
                    className={`h-4 w-4 shrink-0 ${
                      active ? "text-blue-600" : "text-slate-400"
                    }`}
                  />
                  {!collapsed && <span className="truncate">{item.label}</span>}
                </span>
                {!collapsed && item.badge !== undefined && item.badge > 0 && (
                  <span className="rounded-full bg-slate-200/70 px-2 py-0.5 text-[10px] font-semibold text-slate-700">
                    {item.badge}
                  </span>
                )}
              </button>
            );
          })}
        </nav>

        {/* Recent Briefs Quick-Jump */}
        {!collapsed && (
          <div className="mt-6 px-3 flex-1 min-h-0 flex flex-col">
            <div className="px-2 mb-2 flex items-center justify-between">
              <span className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                Recent Briefs
              </span>
              {recentReports.length > 0 && (
                <button
                  type="button"
                  onClick={() => onSelectView("library")}
                  className="text-[11px] text-blue-600 hover:text-blue-700 font-medium"
                >
                  View all
                </button>
              )}
            </div>
            <div className="space-y-0.5 overflow-y-auto pr-1">
              {recentReports.length === 0 ? (
                <p className="px-2 py-2 text-xs text-slate-400">No briefs generated yet.</p>
              ) : (
                recentReports.slice(0, 8).map((rep) => {
                  const selected = rep.id === activeReportId && activeView === "research";
                  return (
                    <button
                      key={rep.id}
                      type="button"
                      onClick={() => onSelectReport(rep.id)}
                      className={`w-full flex items-center gap-2 rounded-lg px-2.5 py-2 text-left transition ${
                        selected
                          ? "bg-blue-50 text-blue-900"
                          : "text-slate-600 hover:bg-slate-50 hover:text-slate-900"
                      }`}
                    >
                      <Star
                        className={`h-3.5 w-3.5 shrink-0 ${
                          rep.starred ? "fill-amber-400 text-amber-400" : "text-slate-300"
                        }`}
                      />
                      <div className="min-w-0 flex-1">
                        <p className="text-xs font-medium truncate">{rep.title}</p>
                        <p className="text-[10px] text-slate-400 truncate">
                          {rep.location || "Global"} · {rep.depth}
                        </p>
                      </div>
                    </button>
                  );
                })
              )}
            </div>
          </div>
        )}
      </div>

      {/* Bottom Signed-in User Profile */}
      <div className="p-3 border-t border-slate-200 bg-slate-50/70">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="h-8 w-8 rounded-full bg-slate-900 text-white text-xs font-semibold flex items-center justify-center shrink-0">
              {getInitials(user.full_name)}
            </div>
            {!collapsed && (
              <div className="min-w-0">
                <p className="text-xs font-semibold text-slate-900 truncate">{user.full_name}</p>
                <p className="text-[11px] text-slate-500 truncate">{user.role}</p>
              </div>
            )}
          </div>
          <button
            type="button"
            onClick={onLogout}
            title="Sign Out"
            className="p-1.5 rounded-md text-slate-400 hover:text-red-600 hover:bg-red-50 transition shrink-0"
          >
            <LogOut className="h-4 w-4" />
          </button>
        </div>
      </div>
    </aside>
  );
}
