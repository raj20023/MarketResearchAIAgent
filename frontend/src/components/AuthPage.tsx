import { useState } from "react";
import { ArrowRight, BarChart3, Lock, ShieldCheck, UserCheck } from "lucide-react";
import { loginDemo, loginUser, registerUser } from "../api";
import type { UserProfile } from "../types";

interface AuthPageProps {
  onAuthenticated: (user: UserProfile) => void;
}

export function AuthPage({ onAuthenticated }: AuthPageProps) {
  const [mode, setMode] = useState<"signin" | "signup">("signin");
  const [fullName, setFullName] = useState("");
  const [role, setRole] = useState("Market Analyst");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      const res =
        mode === "signin"
          ? await loginUser(email, password)
          : await registerUser(fullName, email, password, role);
      onAuthenticated(res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Authentication failed.");
    } finally {
      setLoading(false);
    }
  };

  const handleDemo = async () => {
    setError("");
    setLoading(true);
    try {
      const res = await loginDemo();
      onAuthenticated(res.user);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start demo workspace.");
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen grid lg:grid-cols-12 bg-slate-50">
      {/* Left Executive Brand Column */}
      <div className="lg:col-span-5 bg-slate-900 text-white p-8 md:p-12 flex flex-col justify-between">
        <div>
          <div className="inline-flex items-center gap-2.5">
            <div className="h-9 w-9 rounded-lg bg-white text-slate-900 flex items-center justify-center">
              <BarChart3 className="h-5 w-5" />
            </div>
            <span className="text-base font-semibold tracking-tight">
              Market Research Intelligence
            </span>
          </div>

          <h1 className="mt-12 text-3xl md:text-4xl font-semibold tracking-tight leading-tight text-white">
            Institutional-grade market intelligence, built for decision makers.
          </h1>
          <p className="mt-4 text-sm text-slate-300 leading-relaxed max-w-md">
            Coordinate five specialist research analysts to synthesize live public financials,
            local competitive maps, customer sentiment, and go-to-market strategy into one
            structured workspace.
          </p>
        </div>

        <div className="mt-12 space-y-4 border-t border-slate-800 pt-8">
          <div className="flex items-start gap-3">
            <ShieldCheck className="h-5 w-5 text-slate-300 shrink-0 mt-0.5" />
            <div>
              <p className="text-sm font-medium text-white">Verified Data Provenance</p>
              <p className="text-xs text-slate-400">
                Clear separation between live API telemetry and AI-synthesized estimates.
              </p>
            </div>
          </div>
          <div className="flex items-start gap-3">
            <UserCheck className="h-5 w-5 text-slate-300 shrink-0 mt-0.5" />
            <div>
              <p className="text-sm font-medium text-white">Private Analyst Workspace</p>
              <p className="text-xs text-slate-400">
                Your saved briefs, starred comparisons, and follow-up chats stay scoped to your account.
              </p>
            </div>
          </div>
        </div>
      </div>

      {/* Right Sign-In / Sign-Up Form */}
      <div className="lg:col-span-7 flex items-center justify-center p-6 md:p-12">
        <div className="w-full max-w-md bg-white border border-slate-200 rounded-2xl p-8 shadow-sm">
          <div className="flex items-center justify-between mb-6">
            <div>
              <h2 className="text-xl font-semibold text-slate-900">
                {mode === "signin" ? "Sign in to your workspace" : "Create your analyst account"}
              </h2>
              <p className="text-xs text-slate-500 mt-1">
                {mode === "signin"
                  ? "Access your saved research library and live analysis tools."
                  : "Register to persist reports and collaborate across sessions."}
              </p>
            </div>
            <Lock className="h-5 w-5 text-slate-400 shrink-0" />
          </div>

          {/* Mode Tabs */}
          <div className="grid grid-cols-2 bg-slate-100 p-1 rounded-lg mb-6">
            <button
              type="button"
              onClick={() => {
                setMode("signin");
                setError("");
              }}
              className={`py-1.5 text-xs font-medium rounded-md transition ${
                mode === "signin"
                  ? "bg-white text-slate-900 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Sign In
            </button>
            <button
              type="button"
              onClick={() => {
                setMode("signup");
                setError("");
              }}
              className={`py-1.5 text-xs font-medium rounded-md transition ${
                mode === "signup"
                  ? "bg-white text-slate-900 shadow-xs"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Create Account
            </button>
          </div>

          {error && (
            <div className="mb-4 rounded-lg border border-red-200 bg-red-50 px-3.5 py-2.5 text-xs text-red-700">
              {error}
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            {mode === "signup" && (
              <>
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Full Name
                  </label>
                  <input
                    type="text"
                    required
                    value={fullName}
                    onChange={(e) => setFullName(e.target.value)}
                    placeholder="Alex Morgan"
                    className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-slate-900/10 focus:border-slate-900"
                  />
                </div>
                <div>
                  <label className="block text-xs font-medium text-slate-700 mb-1">
                    Role / Title
                  </label>
                  <select
                    value={role}
                    onChange={(e) => setRole(e.target.value)}
                    className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 focus:outline-none focus:ring-2 focus:ring-slate-900/10 focus:border-slate-900"
                  >
                    <option value="Market Analyst">Market Analyst</option>
                    <option value="Founder / Executive">Founder / Executive</option>
                    <option value="Product Strategist">Product Strategist</option>
                    <option value="Investor / VC">Investor / VC</option>
                    <option value="Management Consultant">Management Consultant</option>
                  </select>
                </div>
              </>
            )}

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Work Email
              </label>
              <input
                type="email"
                required
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                placeholder="name@company.com"
                className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-slate-900/10 focus:border-slate-900"
              />
            </div>

            <div>
              <label className="block text-xs font-medium text-slate-700 mb-1">
                Password
              </label>
              <input
                type="password"
                required
                minLength={mode === "signup" ? 6 : 1}
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                placeholder={mode === "signup" ? "At least 6 characters" : "Enter your password"}
                className="w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2 text-sm text-slate-900 placeholder:text-slate-400 focus:outline-none focus:ring-2 focus:ring-slate-900/10 focus:border-slate-900"
              />
            </div>

            <button
              type="submit"
              disabled={loading}
              className="w-full inline-flex items-center justify-center gap-2 rounded-lg bg-slate-900 hover:bg-slate-800 disabled:opacity-50 px-4 py-2.5 text-sm font-medium text-white transition"
            >
              {loading
                ? "Please wait..."
                : mode === "signin"
                ? "Sign In"
                : "Create Account"}
              <ArrowRight className="h-4 w-4" />
            </button>
          </form>

          <div className="mt-6 pt-5 border-t border-slate-200">
            <button
              type="button"
              disabled={loading}
              onClick={handleDemo}
              className="w-full rounded-lg border border-slate-300 bg-slate-50 hover:bg-slate-100 px-4 py-2 text-xs font-medium text-slate-700 transition"
            >
              Continue with Demo Analyst Workspace
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

