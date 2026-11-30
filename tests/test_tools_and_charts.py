"""Tests for config, models, tools, citation scope, and Plotly charts."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import plotly.graph_objects as go

from config import estimate_cost_usd
from models import (
    CompetitorProfile,
    MarketSizingData,
    PorterFiveForces,
    RegionalShare,
    ResearchConfig,
    SentimentData,
    YearlyProjection,
)
from tools.agent_tools import analyze_competitors, market_size_estimation, swot_analysis
from tools.context import (
    get_collected_citations,
    get_collected_providers,
    record_citation,
    start_citation_scope,
)
from ui.charts import (
    plot_competitor_benchmark,
    plot_market_growth_forecast,
    plot_porters_radar,
    plot_regional_share_donut,
    plot_sentiment_donut,
    plot_tam_sam_som_funnel,
)


def test_research_config_active_agents() -> None:
    cfg = ResearchConfig(
        query="Test",
        use_competitive=True,
        use_trends=False,
        use_consumer=True,
        use_market_size=False,
        use_strategy_gtm=True,
    )
    assert cfg.active_agent_names() == [
        "competitive_analysis_agent",
        "consumer_insights_agent",
        "strategy_gtm_agent",
    ]


def test_estimate_cost_usd() -> None:
    cost = estimate_cost_usd("gpt-4o", prompt_tokens=1_000_000, completion_tokens=500_000)
    assert cost == 7.5


def test_citation_scope_deduplicates() -> None:
    start_citation_scope()
    record_citation("Report A", "SerpAPI", "https://a.com", "snippet", True)
    record_citation("Report A", "SerpAPI", "https://a.com", "snippet", True)
    record_citation("Synthesis", "AI Synthesis", "", "fallback", False)

    citations = get_collected_citations()
    providers = get_collected_providers()
    assert len(citations) == 2
    assert providers == ["AI Synthesis", "SerpAPI"]


def test_charts_return_plotly_figures() -> None:
    sizing = MarketSizingData(
        tam_billions=10.0,
        sam_billions=4.0,
        som_billions=0.5,
        forecast_years=[
            YearlyProjection(year=2026, market_size_billions=10.0),
            YearlyProjection(year=2027, market_size_billions=11.5),
        ],
        regional_breakdown=[
            RegionalShare(region="North America", share_pct=50.0),
            RegionalShare(region="Europe", share_pct=50.0),
        ],
    )
    competitors = [
        CompetitorProfile(name="Alpha", market_cap_billions=12.0, revenue_billions=3.0),
        CompetitorProfile(name="Beta", market_cap_billions=8.0, revenue_billions=2.0),
    ]
    sentiment = SentimentData(positive_pct=60.0, neutral_pct=25.0, negative_pct=15.0)
    forces = PorterFiveForces()

    assert isinstance(plot_tam_sam_som_funnel(sizing), go.Figure)
    assert isinstance(plot_market_growth_forecast(sizing), go.Figure)
    assert isinstance(plot_regional_share_donut(sizing), go.Figure)
    assert isinstance(plot_competitor_benchmark(competitors), go.Figure)
    assert isinstance(plot_sentiment_donut(sentiment), go.Figure)
    assert isinstance(plot_porters_radar(forces), go.Figure)


def test_tools_execute_with_mocked_llm_and_network() -> None:
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(
        content='{"Strengths": ["Scale"], "Weaknesses": ["Cost"], "Opportunities": ["AI"], "Threats": ["Rivals"]}'
    )

    with patch("tools.agent_tools.get_llm", return_value=mock_llm), patch(
        "tools.agent_tools.get_company_data",
        return_value={"name": "Acme", "data_source": "yahoo_finance", "is_public": True, "market_cap": 5e9, "revenue": 1e9},
    ), patch(
        "tools.agent_tools._fetch_google_news_rss",
        return_value=[{"title": "Acme market grows 12% to $50 billion", "source": "Reuters", "published": "2026-10-01", "url": "https://example.com", "snippet": "Acme grows"}],
    ), patch("tools.context.get_repository", side_effect=RuntimeError("disable cache")):
        start_citation_scope()
        comp_res = analyze_competitors.invoke({"company_name": "Acme", "competitors": ["Beta"]})
        assert "Competitive Analysis: Acme" in comp_res

        swot_res = swot_analysis.invoke({"company_name": "Acme"})
        assert swot_res["Strengths"] == ["Scale"]

        ms_res = market_size_estimation.invoke({"industry": "Cloud AI", "region": "global", "include_local": True})
        assert "Market Size Analysis: Cloud AI (global)" in ms_res


def test_cached_tool_preserves_citations(tmp_path, monkeypatch) -> None:
    from storage import ResearchRepository

    monkeypatch.setenv("SERP_API_KEY", "")
    repo = ResearchRepository(tmp_path / "cache_test.db")
    mock_llm = MagicMock()
    mock_llm.invoke.return_value = MagicMock(content="Detailed market sizing synthesis.")

    with patch("tools.context.get_repository", return_value=repo), patch(
        "tools.agent_tools.get_llm", return_value=mock_llm
    ), patch(
        "tools.agent_tools._fetch_google_news_rss",
        return_value=[
            {
                "title": "Robotics market hits $40 billion at 14% CAGR",
                "source": "Reuters",
                "published": "2026-10-01",
                "url": "https://example.com/robotics",
                "snippet": "Robotics grows",
            }
        ],
    ) as rss_mock:
        start_citation_scope()
        market_size_estimation.invoke({"industry": "Robotics", "region": "global", "include_local": False})
        assert len(get_collected_citations()) == 1
        assert rss_mock.call_count == 1

        # Second call hits SQLite cache (RSS is NOT called again) yet still records citations!
        start_citation_scope()
        market_size_estimation.invoke({"industry": "Robotics", "region": "global", "include_local": False})
        assert rss_mock.call_count == 1
        citations = get_collected_citations()
        assert len(citations) == 1
        assert citations[0].url == "https://example.com/robotics"

