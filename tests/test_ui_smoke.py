"""UI smoke tests verifying the full Streamlit dashboard renders populated reports cleanly."""

from __future__ import annotations

from pathlib import Path
import warnings

from streamlit.testing.v1 import AppTest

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
import tools.context as tool_ctx


def _build_fixture_report(report_id: str, title: str) -> ResearchReport:
    return ResearchReport(
        id=report_id,
        config=ResearchConfig(
            query="Specialty coffee shop in Austin",
            location="Austin, TX",
            industry="Food & Beverage",
            depth="Standard",
            model="gpt-4o-mini",
        ),
        markdown_report="# Executive Summary\nAustin specialty coffee is growing at 8.5% CAGR.",
        structured=StructuredResearchPayload(
            report_title=title,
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
                positive_themes=["Fast Wi-Fi"],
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
                pricing_model="Tiered beverage + coworking pass",
                acquisition_channels=["Local Instagram"],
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


def test_streamlit_renders_populated_report_without_errors_or_warnings(
    tmp_path: Path, monkeypatch
) -> None:
    db_file = tmp_path / "ui_smoke.db"
    monkeypatch.setenv("RESEARCH_DB_PATH", str(db_file))
    tool_ctx._repo_instance = None

    repo = ResearchRepository(db_file)
    rep1 = _build_fixture_report("rep001", "Austin Specialty Coffee Market Brief")
    rep2 = _build_fixture_report("rep002", "Second Market Brief")
    repo.save_report(rep1)
    repo.save_report(rep2)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["active_report"] = rep1
        at.run(timeout=30)

        assert not at.exception
        assert any("Austin Specialty Coffee Market Brief" in m.value for m in at.markdown)

        app_deprecations = [
            w
            for w in caught
            if issubclass(w.category, DeprecationWarning)
            and "MarketReaserch" in str(w.filename)
            and ".venv" not in str(w.filename)
        ]
        assert app_deprecations == []
