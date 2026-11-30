"""Tests for SQLite persistence, TTL caching, and multi-format report exporters."""

from __future__ import annotations

import json
from pathlib import Path

from exporters import (
    to_competitors_csv,
    to_html_brief,
    to_json,
    to_markdown,
    to_pdf_bytes,
)
from models import (
    CompetitorProfile,
    ExecutionTelemetry,
    ForceScore,
    GTMStrategy,
    MarketSizingData,
    PorterFiveForces,
    RegionalShare,
    ResearchConfig,
    ResearchReport,
    RoadmapPhase,
    SentimentData,
    SourceCitation,
    StructuredResearchPayload,
    SWOTData,
    TrendItem,
    YearlyProjection,
)
from storage import ResearchRepository


def _sample_report() -> ResearchReport:
    return ResearchReport(
        id="rep001",
        config=ResearchConfig(
            query="Specialty coffee shop in Austin",
            location="Austin, TX",
            industry="Food & Beverage",
            depth="Standard",
            model="gpt-4o-mini",
        ),
        markdown_report="# Executive Summary\nAustin specialty coffee is growing at 8.5% CAGR.",
        structured=StructuredResearchPayload(
            report_title="Austin Specialty Coffee Market Brief",
            executive_summary="Strong local demand with differentiated third-wave positioning.",
            key_takeaways=["8.5% annual growth", "High remote-worker demand"],
            market_sizing=MarketSizingData(
                tam_billions=1.8,
                sam_billions=0.65,
                som_billions=0.05,
                cagr_pct=8.5,
                forecast_years=[
                    YearlyProjection(year=2026, market_size_billions=1.8),
                    YearlyProjection(year=2027, market_size_billions=1.95),
                ],
                regional_breakdown=[
                    RegionalShare(region="Downtown Austin", share_pct=45.0, size_billions=0.81),
                    RegionalShare(region="South Congress", share_pct=55.0, size_billions=0.99),
                ],
            ),
            competitors=[
                CompetitorProfile(
                    name="Houndstooth Coffee",
                    category="Local",
                    positioning="Premium craft espresso",
                    rating=4.7,
                    reviews_count=850,
                    threat_score=8,
                    key_strengths=["Quality beans"],
                    key_weaknesses=["Limited seating"],
                    data_source="google_maps",
                )
            ],
            swot=SWOTData(
                strengths=["Workspace-friendly layout"],
                weaknesses=["Higher initial capex"],
                opportunities=["Subscription bean delivery"],
                threats=["Rising rent"],
            ),
            sentiment=SentimentData(
                positive_pct=72.0,
                neutral_pct=18.0,
                negative_pct=10.0,
                sample_size=120,
                positive_themes=["Fast Wi-Fi", "Latte quality"],
                negative_themes=["Parking scarcity"],
            ),
            trends=[
                TrendItem(
                    title="Cold brew & functional beverages",
                    impact_level="High",
                    timeframe="2026-2028",
                    description="Rapid adoption of oat milk and adaptogenic drinks.",
                )
            ],
            porters_five_forces=PorterFiveForces(
                competitive_rivalry=ForceScore(score=4, rationale="Dense local cafe presence."),
            ),
            gtm_strategy=GTMStrategy(
                target_segments=["Remote tech workers"],
                value_proposition="Quiet productivity meets specialty roast.",
                pricing_model="Tiered beverage + monthly coworking pass",
                acquisition_channels=["Local Instagram", "Tech meetup sponsorships"],
                roadmap=[
                    RoadmapPhase(
                        phase="Phase 1",
                        timeline="0-30 Days",
                        objectives=["Soft launch"],
                        kpis=["200 daily orders"],
                    )
                ],
            ),
            strategic_recommendations=["Launch a monthly remote-work membership pass."],
        ),
        citations=[
            SourceCitation(
                title="Austin Coffee Trends",
                provider="Google News RSS",
                url="https://example.com/news",
                is_live_data=True,
            )
        ],
        telemetry=ExecutionTelemetry(
            model="gpt-4o-mini",
            duration_seconds=4.2,
            prompt_tokens=1000,
            completion_tokens=500,
            total_tokens=1500,
            estimated_cost_usd=0.00045,
        ),
    )


def test_repository_crud_and_cache(tmp_path: Path) -> None:
    repo = ResearchRepository(tmp_path / "test_history.db")
    rep = _sample_report()

    saved_id = repo.save_report(rep)
    assert saved_id == "rep001"

    rows = repo.list_reports(search="Austin")
    assert len(rows) == 1
    assert rows[0]["title"] == "Austin Specialty Coffee Market Brief"

    loaded = repo.get_report("rep001")
    assert loaded is not None
    assert loaded.structured.market_sizing.tam_billions == 1.8

    assert repo.toggle_star("rep001") is True
    assert repo.list_reports()[0]["starred"] == 1

    # Cache hit and expiry
    repo.set_cached_tool("search_news", {"q": "coffee"}, {"text": "cached"}, ttl_seconds=60)
    assert repo.get_cached_tool("search_news", {"q": "coffee"}) == {"text": "cached"}

    repo.set_cached_tool("search_news", {"q": "expired"}, {"text": "old"}, ttl_seconds=1)
    # Force expired timestamp
    with repo._connect() as conn:
        conn.execute("UPDATE tool_cache SET expires_at = 0")
        conn.commit()
    assert repo.get_cached_tool("search_news", {"q": "expired"}) is None

    assert repo.delete_report("rep001") is True
    assert repo.get_report("rep001") is None


def test_all_exporters() -> None:
    rep = _sample_report()

    md = to_markdown(rep)
    assert "Austin Specialty Coffee Market Brief" in md
    assert "Google News RSS" in md

    html_out = to_html_brief(rep)
    assert "<!DOCTYPE html>" in html_out
    assert "Houndstooth Coffee" in html_out

    parsed = json.loads(to_json(rep))
    assert parsed["id"] == "rep001"

    csv_bytes = to_competitors_csv(rep)
    assert b"Houndstooth Coffee" in csv_bytes

    pdf_bytes = to_pdf_bytes(rep)
    assert pdf_bytes.startswith(b"%PDF-")
    assert len(pdf_bytes) > 500

