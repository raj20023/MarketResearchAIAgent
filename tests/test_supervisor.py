"""Tests for Supervisor orchestration, streaming callbacks, and follow-up Q&A."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from models import ResearchConfig, StructuredResearchPayload
from supervisor import Supervisor


def test_supervisor_run_research_streams_and_extracts() -> None:
    mock_graph = MagicMock()
    mock_graph.stream.return_value = [
        {"supervisor": {"messages": [MagicMock(content="")]}},
        {"competitive_analysis_agent": {"messages": [MagicMock(content="Competitor findings")]}},
        {"supervisor": {"messages": [MagicMock(content="# Final Report\nDetailed synthesis.")]}},
    ]

    expected_payload = StructuredResearchPayload(
        report_title="EV Market Report",
        executive_summary="Strong growth across Europe.",
    )

    mock_extractor = MagicMock()
    mock_extractor.invoke.return_value = expected_payload

    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = mock_extractor

    events = []
    cfg = ResearchConfig(
        query="EV market in Europe",
        location="Europe",
        industry="Mobility & Transportation",
        use_competitive=True,
        use_trends=False,
        use_consumer=False,
        use_market_size=False,
        use_strategy_gtm=False,
    )

    sup = Supervisor(model="gpt-4o-mini")
    with patch.object(sup, "_build_supervisor_graph", return_value=mock_graph), patch(
        "supervisor.get_llm", return_value=mock_llm
    ):
        report = sup.run_research(
            cfg, progress_callback=lambda ag, st, msg: events.append((ag, st, msg))
        )

    assert report.markdown_report == "# Final Report\nDetailed synthesis."
    assert report.structured.report_title == "EV Market Report"
    assert "competitive_analysis_agent" in report.telemetry.agents_executed
    assert any(ag == "competitive_analysis_agent" and st == "completed" for ag, st, _ in events)


def test_supervisor_followup_answer() -> None:
    mock_graph = MagicMock()
    mock_graph.stream.return_value = [
        {"supervisor": {"messages": [MagicMock(content="Base report content.")]}}
    ]
    mock_llm = MagicMock()
    mock_llm.with_structured_output.return_value = MagicMock(
        invoke=MagicMock(return_value=StructuredResearchPayload(report_title="Base"))
    )
    mock_llm.invoke.return_value = MagicMock(content="Focus on subscription pricing.")

    sup = Supervisor(model="gpt-4o-mini")
    with patch.object(sup, "_build_supervisor_graph", return_value=mock_graph), patch(
        "supervisor.get_llm", return_value=mock_llm
    ):
        report = sup.run_research(ResearchConfig(query="SaaS pricing"))
        ans = sup.answer_followup(report, "What pricing should we launch with?")

    assert "subscription pricing" in ans


def test_build_agents_emits_no_project_deprecations() -> None:
    import warnings
    from langchain_core.language_models.fake_chat_models import FakeListChatModel
    from agent_definitions import build_agents

    fake_llm = FakeListChatModel(responses=["ok"])
    with patch("agent_definitions.get_llm", return_value=fake_llm), warnings.catch_warnings(
        record=True
    ) as caught:
        warnings.simplefilter("always", DeprecationWarning)
        agents = build_agents(model="gpt-4o-mini", depth="Standard")

    assert len(agents) == 5
    project_deprecations = [
        w
        for w in caught
        if issubclass(w.category, DeprecationWarning)
        and "MarketReaserch" in str(w.filename)
        and ".venv" not in str(w.filename)
    ]
    assert project_deprecations == []

