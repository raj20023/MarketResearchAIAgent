import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Pie,
  PieChart,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  Radar,
  RadarChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type {
  CompetitorProfile,
  MarketSizingData,
  PorterFiveForces,
  SentimentData,
} from "../types";

const PALETTE = ["#1e293b", "#2563eb", "#059669", "#d97706", "#6366f1", "#64748b"];

const tooltipStyle = {
  backgroundColor: "#ffffff",
  borderColor: "#e2e8f0",
  borderRadius: "8px",
  color: "#0f172a",
  fontSize: "12px",
  boxShadow: "0 4px 12px rgba(15, 23, 42, 0.08)",
};

export function TamSamSomChart({ sizing }: { sizing: MarketSizingData }) {
  const data = [
    { stage: "TAM", value: sizing.tam_billions ?? 0, fill: "#1e293b" },
    { stage: "SAM", value: sizing.sam_billions ?? 0, fill: "#2563eb" },
    { stage: "SOM", value: sizing.som_billions ?? 0, fill: "#059669" },
  ].filter((d) => d.value > 0);

  if (data.length === 0) {
    return (
      <div className="h-72 flex items-center justify-center text-xs text-slate-400">
        TAM/SAM/SOM figures were not populated for this query.
      </div>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={285}>
      <BarChart data={data} layout="vertical" margin={{ top: 10, right: 24, left: 10, bottom: 10 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
        <XAxis type="number" stroke="#64748b" fontSize={12} unit="B" />
        <YAxis type="category" dataKey="stage" stroke="#334155" fontSize={12} width={54} />
        <Tooltip contentStyle={tooltipStyle} formatter={(v) => [`$${Number(v).toFixed(2)}B`, "Size"]} />
        <Bar dataKey="value" radius={[0, 6, 6, 0]}>
          {data.map((entry) => (
            <Cell key={entry.stage} fill={entry.fill} />
          ))}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function ForecastAreaChart({ sizing }: { sizing: MarketSizingData }) {
  const data = [...sizing.forecast_years].sort((a, b) => a.year - b.year);
  if (data.length === 0) {
    return (
      <div className="h-72 flex items-center justify-center text-xs text-slate-400">
        5-year forecast trajectory was not populated.
      </div>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={285}>
      <AreaChart data={data} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
        <defs>
          <linearGradient id="corpGrowthFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor="#2563eb" stopOpacity={0.22} />
            <stop offset="95%" stopColor="#2563eb" stopOpacity={0.01} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
        <XAxis dataKey="year" stroke="#64748b" fontSize={12} />
        <YAxis stroke="#64748b" fontSize={12} unit="B" />
        <Tooltip
          contentStyle={tooltipStyle}
          formatter={(v) => [`$${Number(v).toFixed(2)}B`, "Market Size"]}
        />
        <Area
          type="monotone"
          dataKey="market_size_billions"
          stroke="#2563eb"
          strokeWidth={2.2}
          fill="url(#corpGrowthFill)"
        />
      </AreaChart>
    </ResponsiveContainer>
  );
}

export function RegionalDonutChart({ sizing }: { sizing: MarketSizingData }) {
  if (sizing.regional_breakdown.length === 0) {
    return (
      <div className="h-72 flex items-center justify-center text-xs text-slate-400">
        No regional breakdown extracted.
      </div>
    );
  }

  return (
    <ResponsiveContainer width="100%" height={285}>
      <PieChart>
        <Pie
          data={sizing.regional_breakdown}
          dataKey="share_pct"
          nameKey="region"
          cx="50%"
          cy="50%"
          innerRadius={58}
          outerRadius={92}
          paddingAngle={2}
        >
          {sizing.regional_breakdown.map((entry, idx) => (
            <Cell key={entry.region} fill={PALETTE[idx % PALETTE.length]} />
          ))}
        </Pie>
        <Tooltip contentStyle={tooltipStyle} formatter={(v) => [`${Number(v).toFixed(1)}%`, "Share"]} />
        <Legend wrapperStyle={{ fontSize: "12px", color: "#475569" }} />
      </PieChart>
    </ResponsiveContainer>
  );
}

export function CompetitorBenchmarkChart({ competitors }: { competitors: CompetitorProfile[] }) {
  if (competitors.length === 0) {
    return (
      <div className="h-72 flex items-center justify-center text-xs text-slate-400">
        No competitor metrics extracted.
      </div>
    );
  }

  const hasFinancials = competitors.some(
    (c) => c.market_cap_billions != null || c.revenue_billions != null
  );

  const data = competitors.map((c) => ({
    name: c.name,
    marketCap: c.market_cap_billions ?? 0,
    revenue: c.revenue_billions ?? 0,
    threat: c.threat_score,
    ratingScaled: c.rating != null ? Number((c.rating * 2).toFixed(1)) : 0,
  }));

  return (
    <ResponsiveContainer width="100%" height={295}>
      <BarChart data={data} margin={{ top: 10, right: 20, left: 0, bottom: 10 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
        <XAxis dataKey="name" stroke="#475569" fontSize={12} />
        <YAxis stroke="#64748b" fontSize={12} />
        <Tooltip contentStyle={tooltipStyle} />
        <Legend wrapperStyle={{ fontSize: "12px", color: "#475569" }} />
        {hasFinancials ? (
          <>
            <Bar dataKey="marketCap" name="Market Cap ($B)" fill="#1e293b" radius={[5, 5, 0, 0]} />
            <Bar dataKey="revenue" name="Revenue ($B)" fill="#2563eb" radius={[5, 5, 0, 0]} />
          </>
        ) : (
          <>
            <Bar dataKey="threat" name="Threat Score (/10)" fill="#d97706" radius={[5, 5, 0, 0]} />
            <Bar
              dataKey="ratingScaled"
              name="Customer Rating (x2 /10)"
              fill="#059669"
              radius={[5, 5, 0, 0]}
            />
          </>
        )}
      </BarChart>
    </ResponsiveContainer>
  );
}

export function SentimentDonutChart({ sentiment }: { sentiment: SentimentData }) {
  const total = sentiment.positive_pct + sentiment.neutral_pct + sentiment.negative_pct;
  if (total <= 0) {
    return (
      <div className="h-72 flex items-center justify-center text-xs text-slate-400">
        No sentiment distribution extracted.
      </div>
    );
  }

  const data = [
    { name: "Positive", value: sentiment.positive_pct, color: "#059669" },
    { name: "Neutral", value: sentiment.neutral_pct, color: "#94a3b8" },
    { name: "Negative", value: sentiment.negative_pct, color: "#dc2626" },
  ];

  return (
    <ResponsiveContainer width="100%" height={275}>
      <PieChart>
        <Pie
          data={data}
          dataKey="value"
          nameKey="name"
          cx="50%"
          cy="50%"
          innerRadius={60}
          outerRadius={92}
          paddingAngle={2}
        >
          {data.map((d) => (
            <Cell key={d.name} fill={d.color} />
          ))}
        </Pie>
        <Tooltip contentStyle={tooltipStyle} formatter={(v) => [`${Number(v).toFixed(1)}%`, "Share"]} />
        <Legend wrapperStyle={{ fontSize: "12px", color: "#475569" }} />
      </PieChart>
    </ResponsiveContainer>
  );
}

export function PortersRadarChart({ forces }: { forces: PorterFiveForces }) {
  const data = [
    { force: "Rivalry", score: forces.competitive_rivalry.score },
    { force: "Suppliers", score: forces.supplier_power.score },
    { force: "Buyers", score: forces.buyer_power.score },
    { force: "Substitutes", score: forces.threat_of_substitution.score },
    { force: "New Entrants", score: forces.threat_of_new_entry.score },
  ];

  return (
    <ResponsiveContainer width="100%" height={295}>
      <RadarChart data={data} outerRadius={95}>
        <PolarGrid stroke="#e2e8f0" />
        <PolarAngleAxis dataKey="force" stroke="#334155" fontSize={12} />
        <PolarRadiusAxis domain={[0, 5]} tickCount={6} stroke="#94a3b8" fontSize={10} />
        <Radar
          name="Force Intensity (/5)"
          dataKey="score"
          stroke="#1e293b"
          fill="#2563eb"
          fillOpacity={0.18}
        />
        <Tooltip contentStyle={tooltipStyle} />
      </RadarChart>
    </ResponsiveContainer>
  );
}
