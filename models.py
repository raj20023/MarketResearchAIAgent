"""Pydantic data models for structured market research intelligence."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid
from pydantic import BaseModel, Field


class ResearchConfig(BaseModel):
    """User configuration for a market research run."""

    query: str
    location: str = ""
    industry: str = "Auto-Detect / General"
    depth: str = "Standard"
    model: str = "gpt-4o"
    business_stage: str = "General Market Research"
    currency: str = "USD ($)"
    use_competitive: bool = True
    use_trends: bool = True
    use_consumer: bool = True
    use_market_size: bool = True
    use_strategy_gtm: bool = True

    def active_agent_names(self) -> List[str]:
        """Return enabled specialist agent keys in execution order."""
        names: List[str] = []
        if self.use_competitive:
            names.append("competitive_analysis_agent")
        if self.use_trends:
            names.append("market_trends_agent")
        if self.use_consumer:
            names.append("consumer_insights_agent")
        if self.use_market_size:
            names.append("market_sizing_agent")
        if self.use_strategy_gtm:
            names.append("strategy_gtm_agent")
        return names


class YearlyProjection(BaseModel):
    """Single year market size projection point."""

    year: int
    market_size_billions: float = Field(ge=0)


class RegionalShare(BaseModel):
    """Regional market share breakdown."""

    region: str
    share_pct: float = Field(ge=0, le=100)
    size_billions: Optional[float] = None


class MarketSizingData(BaseModel):
    """Structured TAM/SAM/SOM and forecast metrics."""

    tam_billions: Optional[float] = None
    sam_billions: Optional[float] = None
    som_billions: Optional[float] = None
    cagr_pct: Optional[float] = None
    forecast_years: List[YearlyProjection] = Field(default_factory=list)
    regional_breakdown: List[RegionalShare] = Field(default_factory=list)
    key_drivers: List[str] = Field(default_factory=list)
    major_challenges: List[str] = Field(default_factory=list)
    methodology_notes: str = ""


class CompetitorProfile(BaseModel):
    """Structured competitor record."""

    name: str
    category: str = "Unknown"  # Public / Private / Local
    positioning: str = ""
    market_cap_billions: Optional[float] = None
    revenue_billions: Optional[float] = None
    profit_margin_pct: Optional[float] = None
    rating: Optional[float] = None
    reviews_count: Optional[int] = None
    threat_score: int = Field(default=5, ge=1, le=10)
    key_strengths: List[str] = Field(default_factory=list)
    key_weaknesses: List[str] = Field(default_factory=list)
    website: str = ""
    data_source: str = "AI Synthesis"


class SWOTData(BaseModel):
    """SWOT quadrants."""

    strengths: List[str] = Field(default_factory=list)
    weaknesses: List[str] = Field(default_factory=list)
    opportunities: List[str] = Field(default_factory=list)
    threats: List[str] = Field(default_factory=list)


class SentimentData(BaseModel):
    """Structured consumer sentiment and voice-of-customer insights."""

    positive_pct: float = Field(default=0.0, ge=0, le=100)
    neutral_pct: float = Field(default=0.0, ge=0, le=100)
    negative_pct: float = Field(default=0.0, ge=0, le=100)
    sample_size: Optional[int] = None
    sources_used: List[str] = Field(default_factory=list)
    positive_themes: List[str] = Field(default_factory=list)
    negative_themes: List[str] = Field(default_factory=list)
    sample_positive_quotes: List[str] = Field(default_factory=list)
    sample_negative_quotes: List[str] = Field(default_factory=list)
    buyer_personas: List[str] = Field(default_factory=list)


class TrendItem(BaseModel):
    """Emerging market or regulatory trend."""

    title: str
    impact_level: str = "Medium"  # High / Medium / Low
    timeframe: str = "2025-2027"
    description: str = ""
    source_url: str = ""


class ForceScore(BaseModel):
    """Single force rating for Porter's Five Forces."""

    score: int = Field(default=3, ge=1, le=5)
    rationale: str = ""


class PorterFiveForces(BaseModel):
    """Porter's Five Forces industry attractiveness model."""

    competitive_rivalry: ForceScore = Field(default_factory=ForceScore)
    supplier_power: ForceScore = Field(default_factory=ForceScore)
    buyer_power: ForceScore = Field(default_factory=ForceScore)
    threat_of_substitution: ForceScore = Field(default_factory=ForceScore)
    threat_of_new_entry: ForceScore = Field(default_factory=ForceScore)


class RoadmapPhase(BaseModel):
    """Execution phase in Go-To-Market roadmap."""

    phase: str
    timeline: str
    objectives: List[str] = Field(default_factory=list)
    kpis: List[str] = Field(default_factory=list)


class RiskItem(BaseModel):
    """Strategic or operational risk with mitigation."""

    risk: str
    severity: str = "Medium"  # High / Medium / Low
    mitigation: str = ""


class GTMStrategy(BaseModel):
    """Go-To-Market and pricing blueprint."""

    target_segments: List[str] = Field(default_factory=list)
    value_proposition: str = ""
    pricing_model: str = ""
    acquisition_channels: List[str] = Field(default_factory=list)
    roadmap: List[RoadmapPhase] = Field(default_factory=list)
    risks: List[RiskItem] = Field(default_factory=list)


class StructuredResearchPayload(BaseModel):
    """Structured analytical payload extracted from agent synthesis for dashboarding."""

    report_title: str = "Market Research Intelligence Report"
    executive_summary: str = ""
    key_takeaways: List[str] = Field(default_factory=list)
    market_sizing: MarketSizingData = Field(default_factory=MarketSizingData)
    competitors: List[CompetitorProfile] = Field(default_factory=list)
    swot: SWOTData = Field(default_factory=SWOTData)
    sentiment: SentimentData = Field(default_factory=SentimentData)
    trends: List[TrendItem] = Field(default_factory=list)
    porters_five_forces: PorterFiveForces = Field(default_factory=PorterFiveForces)
    gtm_strategy: GTMStrategy = Field(default_factory=GTMStrategy)
    strategic_recommendations: List[str] = Field(default_factory=list)


class SourceCitation(BaseModel):
    """Tracked data source or web citation."""

    title: str
    provider: str
    url: str = ""
    snippet: str = ""
    is_live_data: bool = True


class AgentExecutionStep(BaseModel):
    """Telemetry record for an individual agent or tool step."""

    agent_name: str
    status: str = "completed"
    summary: str = ""
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ExecutionTelemetry(BaseModel):
    """Run telemetry including tokens, cost, duration, and active sources."""

    model: str = "gpt-4o"
    duration_seconds: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    agents_executed: List[str] = Field(default_factory=list)
    data_providers_used: List[str] = Field(default_factory=list)
    steps: List[AgentExecutionStep] = Field(default_factory=list)


class ResearchReport(BaseModel):
    """Complete persisted market research artifact."""

    id: str = Field(default_factory=lambda: str(uuid.uuid4())[:8])
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    starred: bool = False
    config: ResearchConfig
    markdown_report: str
    structured: StructuredResearchPayload = Field(default_factory=StructuredResearchPayload)
    citations: List[SourceCitation] = Field(default_factory=list)
    telemetry: ExecutionTelemetry = Field(default_factory=ExecutionTelemetry)
    chat_history: List[Dict[str, str]] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)

