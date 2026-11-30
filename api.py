"""FastAPI backend with user authentication, SSE streaming, history CRUD, and React SPA serving."""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, Dict, List, Optional

from fastapi import Cookie, Depends, FastAPI, Header, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config import (
    BASE_DIR,
    BUSINESS_STAGES,
    CURRENCIES,
    DEPTH_OPTIONS,
    INDUSTRIES,
    SUPPORTED_MODELS,
    get_settings,
)
from exporters import (
    to_competitors_csv,
    to_html_brief,
    to_json,
    to_markdown,
    to_pdf_bytes,
)
from models import ResearchConfig, ResearchReport
from supervisor import Supervisor
from tools.context import get_repository

FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
SESSION_COOKIE_NAME = "mr_session"

QUICK_TEMPLATES: List[Dict[str, str]] = [
    {
        "id": "local-cafe",
        "label": "Specialty Coffee Market Entry",
        "query": (
            "I want to launch a specialty coffee shop and remote-work cafe in Austin, TX. "
            "Estimate local market size, key competitors, customer sentiment, and a launch strategy."
        ),
        "location": "Austin, TX",
        "industry": "Food & Beverage",
        "business_stage": "New Entrant / Startup Launch",
    },
    {
        "id": "saas-streaming",
        "label": "Streaming Competitive Benchmark",
        "query": (
            "Compare Netflix, Disney+, and Warner Bros. Discovery in global video streaming: "
            "financials, subscriber trends, consumer sentiment, and strategic positioning."
        ),
        "location": "Global",
        "industry": "Media & Entertainment",
        "business_stage": "Enterprise Strategy & M&A",
    },
    {
        "id": "ev-europe",
        "label": "European EV Market Sizing",
        "query": (
            "Analyze the electric vehicle (EV) market size in Europe with 5-year CAGR "
            "projections, regulatory tailwinds, and top OEM competition."
        ),
        "location": "Europe",
        "industry": "Mobility & Transportation",
        "business_stage": "Investor / Due Diligence",
    },
    {
        "id": "ai-health",
        "label": "AI Clinical Documentation Market",
        "query": (
            "Evaluate market opportunity for an AI clinical documentation assistant "
            "for outpatient clinics in the United States."
        ),
        "location": "United States",
        "industry": "Healthcare & Biotech",
        "business_stage": "New Entrant / Startup Launch",
    },
]

app = FastAPI(
    title="Market Research Intelligence API",
    version="2.1.0",
    description="Authenticated multi-agent market research API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RegisterRequest(BaseModel):
    full_name: str = Field(min_length=2, max_length=80)
    email: str = Field(min_length=5, max_length=120)
    password: str = Field(min_length=6, max_length=128)
    role: str = Field(default="Market Analyst", max_length=60)


class LoginRequest(BaseModel):
    email: str = Field(min_length=5, max_length=120)
    password: str = Field(min_length=1, max_length=128)


class ApiKeyRequest(BaseModel):
    openai_api_key: str = Field(min_length=10)


class FollowupRequest(BaseModel):
    question: str = Field(min_length=2)


def _extract_token(
    mr_session: Optional[str] = Cookie(default=None),
    authorization: Optional[str] = Header(default=None),
) -> str:
    if authorization and authorization.lower().startswith("bearer "):
        return authorization.split(" ", 1)[1].strip()
    return (mr_session or "").strip()


def require_user(token: str = Depends(_extract_token)) -> Dict[str, Any]:
    """Resolve authenticated user from session cookie or Bearer token."""
    user = get_repository().get_user_by_session(token)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    return user


def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=7 * 24 * 3600,
    )


# ======================== AUTH ENDPOINTS ========================


@app.post("/api/auth/register")
def register(body: RegisterRequest, response: Response) -> Dict[str, Any]:
    """Create a new user account and open an authenticated session."""
    if "@" not in body.email:
        raise HTTPException(status_code=400, detail="Please provide a valid email address.")
    repo = get_repository()
    try:
        user = repo.create_user(
            email=body.email,
            password=body.password,
            full_name=body.full_name,
            role=body.role,
        )
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    token = repo.create_session(user["id"])
    _set_session_cookie(response, token)
    return {"user": user, "token": token}


@app.post("/api/auth/login")
def login(body: LoginRequest, response: Response) -> Dict[str, Any]:
    """Sign in with email and password."""
    repo = get_repository()
    user = repo.authenticate_user(body.email, body.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    token = repo.create_session(user["id"])
    _set_session_cookie(response, token)
    return {"user": user, "token": token}


@app.post("/api/auth/demo")
def login_demo(response: Response) -> Dict[str, Any]:
    """Sign in directly to the built-in Demo Analyst workspace."""
    repo = get_repository()
    user = repo.get_or_create_demo_user()
    token = repo.create_session(user["id"])
    _set_session_cookie(response, token)
    return {"user": user, "token": token}


@app.post("/api/auth/logout")
def logout(response: Response, token: str = Depends(_extract_token)) -> Dict[str, Any]:
    """Invalidate active session and clear cookie."""
    get_repository().delete_session(token)
    response.delete_cookie(SESSION_COOKIE_NAME)
    return {"ok": True}


@app.get("/api/auth/me")
def get_me(user: Dict[str, Any] = Depends(require_user)) -> Dict[str, Any]:
    """Return the signed-in user's profile."""
    return {"user": user}


# ======================== METADATA & SETTINGS ========================


@app.get("/api/health")
def health() -> Dict[str, Any]:
    """Return provider health and UI configuration metadata."""
    s = get_settings()
    return {
        "status": "ok",
        "providers": {
            "openai": s.has_openai,
            "serpapi": s.has_serp_api,
            "newsapi": s.has_news_api,
            "google_maps": s.has_google_maps,
        },
        "options": {
            "default_model": s.default_model,
            "models": SUPPORTED_MODELS,
            "industries": INDUSTRIES,
            "business_stages": BUSINESS_STAGES,
            "currencies": CURRENCIES,
            "depths": DEPTH_OPTIONS,
            "templates": QUICK_TEMPLATES,
        },
    }


@app.post("/api/settings/api-key")
def set_openai_key(
    body: ApiKeyRequest, _user: Dict[str, Any] = Depends(require_user)
) -> Dict[str, Any]:
    """Set OpenAI API key in the active server process environment."""
    cleaned = body.openai_api_key.strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="API key cannot be empty.")
    os.environ["OPENAI_API_KEY"] = cleaned
    return {"ok": True, "openai": True}


# ======================== RESEARCH & REPORTS ========================


@app.post("/api/research", response_model=ResearchReport)
def run_research_sync(
    config: ResearchConfig, user: Dict[str, Any] = Depends(require_user)
) -> ResearchReport:
    """Execute multi-agent market research synchronously and persist to SQLite."""
    settings = get_settings()
    if not settings.has_openai:
        raise HTTPException(status_code=400, detail="OPENAI_API_KEY is not configured.")
    sup = Supervisor(model=config.model)
    report = sup.run_research(config)
    get_repository().save_report(report, user_id=user["id"])
    return report


@app.post("/api/research/stream")
async def run_research_stream(
    config: ResearchConfig, user: Dict[str, Any] = Depends(require_user)
) -> StreamingResponse:
    """Stream live multi-agent progress events (SSE) followed by the final ResearchReport."""
    settings = get_settings()
    if not settings.has_openai:
        raise HTTPException(status_code=400, detail="OPENAI_API_KEY is not configured.")

    queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue()
    loop = asyncio.get_running_loop()
    user_id = user["id"]

    def _progress(agent_name: str, status: str, detail: str) -> None:
        loop.call_soon_threadsafe(
            queue.put_nowait,
            {
                "type": "progress",
                "agent_name": agent_name,
                "status": status,
                "detail": detail,
            },
        )

    def _worker() -> None:
        try:
            sup = Supervisor(model=config.model)
            report = sup.run_research(config, progress_callback=_progress)
            get_repository().save_report(report, user_id=user_id)
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {"type": "complete", "report": report.model_dump()},
            )
        except Exception as exc:
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {"type": "error", "message": str(exc)},
            )

    asyncio.create_task(asyncio.to_thread(_worker))

    async def event_generator():
        while True:
            item = await queue.get()
            yield f"data: {json.dumps(item, default=str)}\n\n"
            if item["type"] in ("complete", "error"):
                break

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/reports")
def list_reports(
    search: str = Query(default=""),
    limit: int = Query(default=50, ge=1, le=200),
    user: Dict[str, Any] = Depends(require_user),
) -> List[Dict[str, Any]]:
    """List saved research reports for the signed-in user."""
    return get_repository().list_reports(search=search, limit=limit, user_id=user["id"])


@app.get("/api/reports/{report_id}", response_model=ResearchReport)
def get_report(
    report_id: str, user: Dict[str, Any] = Depends(require_user)
) -> ResearchReport:
    """Fetch a full saved ResearchReport."""
    rep = get_repository().get_report(report_id, user_id=user["id"])
    if rep is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    return rep


@app.post("/api/reports/{report_id}/star")
def toggle_star(
    report_id: str, user: Dict[str, Any] = Depends(require_user)
) -> Dict[str, Any]:
    """Toggle starred status for a report."""
    repo = get_repository()
    if repo.get_report(report_id, user_id=user["id"]) is None:
        raise HTTPException(status_code=404, detail="Report not found.")
    starred = repo.toggle_star(report_id, user_id=user["id"])
    return {"id": report_id, "starred": starred}


@app.delete("/api/reports/{report_id}")
def delete_report(
    report_id: str, user: Dict[str, Any] = Depends(require_user)
) -> Dict[str, Any]:
    """Delete a saved report."""
    deleted = get_repository().delete_report(report_id, user_id=user["id"])
    if not deleted:
        raise HTTPException(status_code=404, detail="Report not found.")
    return {"deleted": True, "id": report_id}


@app.post("/api/reports/{report_id}/followup")
def answer_followup(
    report_id: str,
    body: FollowupRequest,
    user: Dict[str, Any] = Depends(require_user),
) -> Dict[str, Any]:
    """Answer a follow-up question grounded in an existing report."""
    settings = get_settings()
    if not settings.has_openai:
        raise HTTPException(status_code=400, detail="OPENAI_API_KEY is not configured.")

    repo = get_repository()
    report = repo.get_report(report_id, user_id=user["id"])
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")

    sup = Supervisor(model=report.config.model)
    report.chat_history.append({"role": "user", "content": body.question.strip()})
    answer = sup.answer_followup(report, body.question.strip())
    report.chat_history.append({"role": "assistant", "content": answer})
    repo.save_report(report, user_id=user["id"])
    return {"answer": answer, "chat_history": report.chat_history}


@app.get("/api/reports/{report_id}/export/{fmt}")
def export_report(
    report_id: str, fmt: str, user: Dict[str, Any] = Depends(require_user)
) -> Response:
    """Download a report in md, html, pdf, csv, or json format."""
    report = get_repository().get_report(report_id, user_id=user["id"])
    if report is None:
        raise HTTPException(status_code=404, detail="Report not found.")

    fmt_lower = fmt.lower()
    if fmt_lower == "md":
        return Response(
            content=to_markdown(report),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="market_research_{report_id}.md"'},
        )
    if fmt_lower == "html":
        return Response(
            content=to_html_brief(report),
            media_type="text/html; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="market_research_{report_id}.html"'},
        )
    if fmt_lower == "pdf":
        return Response(
            content=to_pdf_bytes(report),
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="market_research_{report_id}.pdf"'},
        )
    if fmt_lower == "csv":
        return Response(
            content=to_competitors_csv(report),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="competitors_{report_id}.csv"'},
        )
    if fmt_lower == "json":
        return Response(
            content=to_json(report),
            media_type="application/json; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="market_research_{report_id}.json"'},
        )
    raise HTTPException(status_code=400, detail=f"Unsupported export format: {fmt}")


# Serve built React SPA when frontend/dist exists
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        target = FRONTEND_DIST / full_path
        if full_path and target.is_file():
            return FileResponse(str(target))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
