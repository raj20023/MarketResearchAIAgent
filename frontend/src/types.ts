export interface UserProfile {
  id: string;
  email: string;
  full_name: string;
  role: string;
  created_at: string;
}

export interface ResearchConfig {
  query: string;
  location: string;
  industry: string;
  depth: string;
  model: string;
  business_stage: string;
  currency: string;
  use_competitive: boolean;
  use_trends: boolean;
  use_consumer: boolean;
  use_market_size: boolean;
  use_strategy_gtm: boolean;
}

export interface YearlyProjection {
  year: number;
  market_size_billions: number;
}

export interface RegionalShare {
  region: string;
  share_pct: number;
  size_billions?: number | null;
}

export interface MarketSizingData {
  tam_billions?: number | null;
  sam_billions?: number | null;
  som_billions?: number | null;
  cagr_pct?: number | null;
  forecast_years: YearlyProjection[];
  regional_breakdown: RegionalShare[];
  key_drivers: string[];
  major_challenges: string[];
  methodology_notes: string;
}

export interface CompetitorProfile {
  name: string;
  category: string;
  positioning: string;
  market_cap_billions?: number | null;
  revenue_billions?: number | null;
  profit_margin_pct?: number | null;
  rating?: number | null;
  reviews_count?: number | null;
  threat_score: number;
  key_strengths: string[];
  key_weaknesses: string[];
  website: string;
  data_source: string;
}

export interface SWOTData {
  strengths: string[];
  weaknesses: string[];
  opportunities: string[];
  threats: string[];
}

export interface SentimentData {
  positive_pct: number;
  neutral_pct: number;
  negative_pct: number;
  sample_size?: number | null;
  sources_used: string[];
  positive_themes: string[];
  negative_themes: string[];
  sample_positive_quotes: string[];
  sample_negative_quotes: string[];
  buyer_personas: string[];
}

export interface TrendItem {
  title: string;
  impact_level: string;
  timeframe: string;
  description: string;
  source_url: string;
}

export interface ForceScore {
  score: number;
  rationale: string;
}

export interface PorterFiveForces {
  competitive_rivalry: ForceScore;
  supplier_power: ForceScore;
  buyer_power: ForceScore;
  threat_of_substitution: ForceScore;
  threat_of_new_entry: ForceScore;
}

export interface RoadmapPhase {
  phase: string;
  timeline: string;
  objectives: string[];
  kpis: string[];
}

export interface RiskItem {
  risk: string;
  severity: string;
  mitigation: string;
}

export interface GTMStrategy {
  target_segments: string[];
  value_proposition: string;
  pricing_model: string;
  acquisition_channels: string[];
  roadmap: RoadmapPhase[];
  risks: RiskItem[];
}

export interface StructuredResearchPayload {
  report_title: string;
  executive_summary: string;
  key_takeaways: string[];
  market_sizing: MarketSizingData;
  competitors: CompetitorProfile[];
  swot: SWOTData;
  sentiment: SentimentData;
  trends: TrendItem[];
  porters_five_forces: PorterFiveForces;
  gtm_strategy: GTMStrategy;
  strategic_recommendations: string[];
}

export interface SourceCitation {
  title: string;
  provider: string;
  url: string;
  snippet: string;
  is_live_data: boolean;
}

export interface AgentExecutionStep {
  agent_name: string;
  status: string;
  summary: string;
  timestamp: string;
}

export interface ExecutionTelemetry {
  model: string;
  duration_seconds: number;
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  estimated_cost_usd: number;
  agents_executed: string[];
  data_providers_used: string[];
  steps: AgentExecutionStep[];
}

export interface ChatMessage {
  role: "user" | "assistant" | string;
  content: string;
}

export interface ResearchReport {
  id: string;
  created_at: string;
  starred: boolean;
  config: ResearchConfig;
  markdown_report: string;
  structured: StructuredResearchPayload;
  citations: SourceCitation[];
  telemetry: ExecutionTelemetry;
  chat_history: ChatMessage[];
}

export interface ReportSummary {
  id: string;
  user_id?: string;
  created_at: string;
  title: string;
  query: string;
  location: string;
  industry: string;
  depth: string;
  model: string;
  starred: number;
}

export interface QuickTemplate {
  id: string;
  label: string;
  query: string;
  location: string;
  industry: string;
  business_stage: string;
}

export interface HealthResponse {
  status: string;
  providers: {
    openai: boolean;
    serpapi: boolean;
    newsapi: boolean;
    google_maps: boolean;
  };
  options: {
    default_model: string;
    models: string[];
    industries: string[];
    business_stages: string[];
    currencies: string[];
    depths: string[];
    templates: QuickTemplate[];
  };
}

export interface StreamProgressEvent {
  type: "progress" | "complete" | "error";
  agent_name?: string;
  status?: string;
  detail?: string;
  report?: ResearchReport;
  message?: string;
}
