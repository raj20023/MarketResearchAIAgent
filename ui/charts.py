"""Interactive Plotly charts for Market Research AI."""

from __future__ import annotations

from typing import List, Optional

import plotly.graph_objects as go

from models import CompetitorProfile, MarketSizingData, PorterFiveForces, SentimentData


def _apply_clean_layout(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=15)),
        height=height,
        margin=dict(l=24, r=24, t=48, b=24),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
    )
    return fig


def plot_tam_sam_som_funnel(sizing: MarketSizingData) -> Optional[go.Figure]:
    """Render TAM -> SAM -> SOM funnel chart when figures are available."""
    stages = []
    values = []
    for label, val in [
        ("TAM (Total Addressable)", sizing.tam_billions),
        ("SAM (Serviceable Available)", sizing.sam_billions),
        ("SOM (Serviceable Obtainable)", sizing.som_billions),
    ]:
        if val is not None and val > 0:
            stages.append(label)
            values.append(round(val, 2))
    if not stages:
        return None

    fig = go.Figure(
        go.Funnel(
            y=stages,
            x=values,
            textinfo="value+percent initial",
            texttemplate="$%{x:,.2f}B (%{percentInitial})",
            marker=dict(color=["#1d4ed8", "#2563eb", "#38bdf8"][: len(stages)]),
        )
    )
    return _apply_clean_layout(fig, "Market Opportunity Funnel ($ Billions)")


def plot_market_growth_forecast(sizing: MarketSizingData) -> Optional[go.Figure]:
    """Render 5-year market growth projection line/area chart."""
    if not sizing.forecast_years:
        return None

    pts = sorted(sizing.forecast_years, key=lambda x: x.year)
    years = [str(p.year) for p in pts]
    vals = [round(p.market_size_billions, 2) for p in pts]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=years,
            y=vals,
            mode="lines+markers+text",
            text=[f"${v:,.1f}B" for v in vals],
            textposition="top center",
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.14)",
            line=dict(color="#3b82f6", width=3),
            marker=dict(size=8, color="#1d4ed8"),
            name="Market Size ($B)",
        )
    )
    fig.update_yaxes(title_text="Market Size ($ Billions)", gridcolor="rgba(148,163,184,0.18)")
    fig.update_xaxes(title_text="Year")
    return _apply_clean_layout(fig, "Projected Market Growth Trajectory")


def plot_regional_share_donut(sizing: MarketSizingData) -> Optional[go.Figure]:
    """Render regional share donut chart."""
    if not sizing.regional_breakdown:
        return None

    labels = [r.region for r in sizing.regional_breakdown]
    vals = [r.share_pct for r in sizing.regional_breakdown]

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=vals,
            hole=0.52,
            textinfo="label+percent",
            marker=dict(colors=["#2563eb", "#0ea5e9", "#10b981", "#f59e0b", "#8b5cf6", "#ec4899"]),
        )
    )
    return _apply_clean_layout(fig, "Regional Market Share Breakdown")


def plot_competitor_benchmark(competitors: List[CompetitorProfile]) -> Optional[go.Figure]:
    """Render competitor comparison bar chart (financials or threat/rating scores)."""
    if not competitors:
        return None

    has_financials = any(
        c.market_cap_billions is not None or c.revenue_billions is not None for c in competitors
    )
    names = [c.name for c in competitors]

    fig = go.Figure()
    if has_financials:
        fig.add_trace(
            go.Bar(
                name="Market Cap ($B)",
                x=names,
                y=[c.market_cap_billions or 0 for c in competitors],
                marker_color="#2563eb",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Revenue ($B)",
                x=names,
                y=[c.revenue_billions or 0 for c in competitors],
                marker_color="#10b981",
            )
        )
        fig.update_layout(barmode="group")
        fig.update_yaxes(title_text="$ Billions", gridcolor="rgba(148,163,184,0.18)")
        return _apply_clean_layout(fig, "Competitor Financial Scale ($B)")

    fig.add_trace(
        go.Bar(
            name="Competitive Threat Score (/10)",
            x=names,
            y=[c.threat_score for c in competitors],
            marker_color="#f59e0b",
        )
    )
    if any(c.rating is not None for c in competitors):
        fig.add_trace(
            go.Bar(
                name="Customer Rating (x2 scaled to /10)",
                x=names,
                y=[(c.rating or 0) * 2 for c in competitors],
                marker_color="#10b981",
            )
        )
        fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 10.5], title_text="Score (0–10)", gridcolor="rgba(148,163,184,0.18)")
    return _apply_clean_layout(fig, "Competitor Threat & Rating Benchmark")


def plot_sentiment_donut(sentiment: SentimentData) -> Optional[go.Figure]:
    """Render consumer sentiment breakdown donut."""
    total = sentiment.positive_pct + sentiment.neutral_pct + sentiment.negative_pct
    if total <= 0:
        return None

    fig = go.Figure(
        go.Pie(
            labels=["Positive", "Neutral", "Negative"],
            values=[sentiment.positive_pct, sentiment.neutral_pct, sentiment.negative_pct],
            hole=0.58,
            marker=dict(colors=["#10b981", "#64748b", "#ef4444"]),
            textinfo="label+percent",
        )
    )
    return _apply_clean_layout(fig, "Consumer Sentiment Distribution", height=320)


def plot_porters_radar(forces: PorterFiveForces) -> go.Figure:
    """Render Porter's Five Forces 1-5 radar chart."""
    categories = [
        "Competitive Rivalry",
        "Supplier Power",
        "Buyer Power",
        "Threat of Substitution",
        "Threat of New Entry",
    ]
    scores = [
        forces.competitive_rivalry.score,
        forces.supplier_power.score,
        forces.buyer_power.score,
        forces.threat_of_substitution.score,
        forces.threat_of_new_entry.score,
    ]
    # Close polygon
    categories_closed = categories + [categories[0]]
    scores_closed = scores + [scores[0]]

    fig = go.Figure(
        go.Scatterpolar(
            r=scores_closed,
            theta=categories_closed,
            fill="toself",
            fillcolor="rgba(59, 130, 246, 0.22)",
            line=dict(color="#3b82f6", width=2.5),
            name="Force Intensity (1=Low, 5=High)",
        )
    )
    fig.update_layout(
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 5], dtick=1, gridcolor="rgba(148,163,184,0.25)"),
            angularaxis=dict(gridcolor="rgba(148,163,184,0.25)"),
        )
    )
    return _apply_clean_layout(fig, "Porter's Five Forces Intensity", height=360)

