"""Shared runtime context: lazy LLM factory, citation tracker, and tool cache."""

from __future__ import annotations

import contextvars
import logging
from typing import Any, Callable, Dict, List, Optional

from langchain_openai import ChatOpenAI

from config import get_settings
from models import SourceCitation
from storage import ResearchRepository

logger = logging.getLogger(__name__)

_citations_var: contextvars.ContextVar[Optional[List[SourceCitation]]] = contextvars.ContextVar(
    "research_citations", default=None
)
_providers_var: contextvars.ContextVar[Optional[set]] = contextvars.ContextVar(
    "research_providers", default=None
)

_repo_instance: Optional[ResearchRepository] = None


def get_repository() -> ResearchRepository:
    """Return singleton SQLite repository respecting current settings."""
    global _repo_instance
    settings = get_settings()
    if _repo_instance is None or _repo_instance.db_path != settings.db_path:
        _repo_instance = ResearchRepository(settings.db_path)
    return _repo_instance


def start_citation_scope() -> None:
    """Initialize fresh citation and provider tracking for a research run."""
    _citations_var.set([])
    _providers_var.set(set())


def record_citation(
    title: str,
    provider: str,
    url: str = "",
    snippet: str = "",
    is_live_data: bool = True,
) -> None:
    """Record a data source or citation in the current run scope."""
    providers = _providers_var.get()
    if providers is not None:
        providers.add(provider)

    citations = _citations_var.get()
    if citations is None:
        return

    # Deduplicate by (provider, title, url)
    key = (provider, title.strip(), url.strip())
    for existing in citations:
        if (existing.provider, existing.title.strip(), existing.url.strip()) == key:
            return
    citations.append(
        SourceCitation(
            title=title.strip()[:200],
            provider=provider,
            url=url.strip(),
            snippet=snippet.strip()[:300],
            is_live_data=is_live_data,
        )
    )


def get_collected_citations() -> List[SourceCitation]:
    """Return collected citations for the active scope."""
    return list(_citations_var.get() or [])


def get_collected_providers() -> List[str]:
    """Return sorted list of data providers used in the active scope."""
    return sorted(_providers_var.get() or set())


def get_llm(model: Optional[str] = None, temperature: float = 0.1) -> ChatOpenAI:
    """Create a ChatOpenAI instance lazily using current environment settings."""
    settings = get_settings()
    if not settings.has_openai:
        raise ValueError(
            "OPENAI_API_KEY is not configured. Set it in .env or enter it in the sidebar."
        )
    chosen_model = model or settings.default_model
    kwargs: Dict[str, Any] = {
        "model": chosen_model,
        "api_key": settings.openai_api_key,
        "timeout": 60,
        "max_retries": 2,
    }
    # o-series reasoning models do not accept custom temperature
    if not chosen_model.startswith("o"):
        kwargs["temperature"] = temperature
    return ChatOpenAI(**kwargs)


def cached_tool_call(
    tool_name: str,
    params: Dict[str, Any],
    fn: Callable[[], Any],
    ttl_seconds: Optional[int] = None,
) -> Any:
    """Execute fn() with SQLite TTL caching; bypass cache gracefully on DB error."""
    settings = get_settings()
    ttl = settings.cache_ttl_seconds if ttl_seconds is None else ttl_seconds
    try:
        repo = get_repository()
        cached = repo.get_cached_tool(tool_name, params)
        if cached is not None:
            logger.debug("Cache hit for %s", tool_name)
            return cached
    except Exception as exc:
        logger.debug("Cache read skipped for %s: %s", tool_name, exc)

    result = fn()

    try:
        repo = get_repository()
        repo.set_cached_tool(tool_name, params, result, ttl_seconds=ttl)
    except Exception as exc:
        logger.debug("Cache write skipped for %s: %s", tool_name, exc)

    return result

