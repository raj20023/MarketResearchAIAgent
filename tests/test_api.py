"""Tests for FastAPI auth, user-scoped reports, SSE streaming, exports, and React SPA."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

import api
from models import (
    CompetitorProfile,
    MarketSizingData,
    ResearchConfig,
    ResearchReport,
    SentimentData,
    StructuredResearchPayload,
)
from storage import ResearchRepository
import tools.context as tool_ctx


def _mock_report() -> ResearchReport:
    return ResearchReport(
        id="api001",
        config=ResearchConfig(query="Cloud FinOps market", location="Global"),
        markdown_report="# Cloud FinOps\nGrowing rapidly.",
        structured=StructuredResearchPayload(
            report_title="Cloud FinOps Intelligence",
            executive_summary="Rapid enterprise adoption.",
            market_sizing=MarketSizingData(tam_billions=12.4, cagr_pct=16.2),
            competitors=[CompetitorProfile(name="CloudZero", threat_score=8)],
            sentiment=SentimentData(positive_pct=70.0, neutral_pct=20.0, negative_pct=10.0),
        ),
    )


def test_auth_reports_streaming_and_exports(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "api_test.db"
    monkeypatch.setenv("RESEARCH_DB_PATH", str(db_file))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key-123456")
    tool_ctx._repo_instance = None

    repo = ResearchRepository(db_file)
    client = TestClient(api.app)

    # Unauthenticated access to protected routes is rejected
    assert client.get("/api/auth/me").status_code == 401
    assert client.get("/api/reports").status_code == 401

    # Register new user (sets session cookie)
    reg = client.post(
        "/api/auth/register",
        json={
            "full_name": "Priya Patel",
            "email": "priya@example.com",
            "password": "secure-password-1",
            "role": "Strategy Lead",
        },
    )
    assert reg.status_code == 200
    assert reg.json()["user"]["email"] == "priya@example.com"

    # Duplicate registration fails with 409
    dup = client.post(
        "/api/auth/register",
        json={
            "full_name": "Priya Patel",
            "email": "priya@example.com",
            "password": "secure-password-1",
        },
    )
    assert dup.status_code == 409

    # Health check
    health_resp = client.get("/api/health")
    assert health_resp.status_code == 200
    assert health_resp.json()["providers"]["openai"] is True

    # Sync research endpoint with mocked Supervisor
    sample = _mock_report()
    with patch("api.Supervisor") as sup_cls:
        sup_cls.return_value.run_research.return_value = sample
        sup_cls.return_value.answer_followup.return_value = "Prioritize enterprise CFOs."

        res = client.post("/api/research", json={"query": "Cloud FinOps market"})
        assert res.status_code == 200
        assert res.json()["id"] == "api001"

        assert len(client.get("/api/reports").json()) == 1
        assert (
            client.get("/api/reports/api001").json()["structured"]["report_title"]
            == "Cloud FinOps Intelligence"
        )
        assert client.post("/api/reports/api001/star").json()["starred"] is True

        fu = client.post("/api/reports/api001/followup", json={"question": "Who is the ICP?"})
        assert fu.status_code == 200
        assert fu.json()["answer"] == "Prioritize enterprise CFOs."
        assert len(fu.json()["chat_history"]) == 2

    # All 5 export formats
    assert client.get("/api/reports/api001/export/md").status_code == 200
    assert client.get("/api/reports/api001/export/html").status_code == 200
    assert client.get("/api/reports/api001/export/json").status_code == 200
    assert b"CloudZero" in client.get("/api/reports/api001/export/csv").content
    assert client.get("/api/reports/api001/export/pdf").content.startswith(b"%PDF-")

    # SSE stream endpoint
    def fake_stream(cfg, progress_callback=None):
        if progress_callback:
            progress_callback("market_trends_agent", "completed", "Found trends")
        return sample

    with patch("api.Supervisor") as sup_cls:
        sup_cls.return_value.run_research.side_effect = fake_stream
        stream_resp = client.post("/api/research/stream", json={"query": "Cloud FinOps"})
        assert stream_resp.status_code == 200
        assert '"type": "progress"' in stream_resp.text
        assert '"type": "complete"' in stream_resp.text

    # Second user cannot access User 1's report
    client2 = TestClient(api.app)
    demo_resp = client2.post("/api/auth/demo")
    assert demo_resp.status_code == 200
    assert client2.get("/api/reports/api001").status_code == 404

    # Logout invalidates session
    assert client.post("/api/auth/logout").status_code == 200
    assert client.get("/api/auth/me").status_code == 401

    # Login back in and delete report
    login_resp = client.post(
        "/api/auth/login",
        json={"email": "priya@example.com", "password": "secure-password-1"},
    )
    assert login_resp.status_code == 200
    assert client.delete("/api/reports/api001").json()["deleted"] is True
    assert repo.get_report("api001") is None

    # Built React SPA served at /
    if api.FRONTEND_DIST.exists():
        spa = client.get("/")
        assert spa.status_code == 200
        assert '<div id="root"></div>' in spa.text
