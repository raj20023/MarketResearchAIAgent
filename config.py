"""Centralized configuration and model metadata for Market Research AI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DEFAULT_DB_PATH = DATA_DIR / "research_history.db"

SUPPORTED_MODELS: List[str] = [
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-4.1",
    "gpt-4.1-mini",
    "o3-mini",
]

# Approximate USD cost per 1M tokens (input, output) for telemetry estimation
MODEL_PRICING_PER_1M: Dict[str, Dict[str, float]] = {
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4.1": {"input": 2.00, "output": 8.00},
    "gpt-4.1-mini": {"input": 0.40, "output": 1.60},
    "o3-mini": {"input": 1.10, "output": 4.40},
}

INDUSTRIES: List[str] = [
    "Auto-Detect / General",
    "Technology & SaaS",
    "Artificial Intelligence",
    "Healthcare & Biotech",
    "Fintech & Finance",
    "E-Commerce & Retail",
    "EdTech & Education",
    "Food & Beverage",
    "Manufacturing & Industrial",
    "Media & Entertainment",
    "Real Estate & PropTech",
    "Mobility & Transportation",
    "Clean Energy & Climate",
]

BUSINESS_STAGES: List[str] = [
    "General Market Research",
    "New Entrant / Startup Launch",
    "SMB Growth & Local Expansion",
    "Enterprise Strategy & M&A",
    "Investor / Due Diligence",
]

CURRENCIES: List[str] = ["USD ($)", "EUR (€)", "GBP (£)", "INR (₹)"]

DEPTH_OPTIONS: List[str] = ["Basic", "Standard", "Comprehensive"]


@dataclass
class Settings:
    """Runtime settings read dynamically from environment variables."""

    openai_api_key: str = ""
    news_api_key: str = ""
    serp_api_key: str = ""
    google_maps_api_key: str = ""
    default_model: str = "gpt-4o"
    cache_ttl_seconds: int = 3600
    request_timeout_seconds: int = 15
    db_path: Path = DEFAULT_DB_PATH

    @property
    def has_openai(self) -> bool:
        return bool(self.openai_api_key.strip())

    @property
    def has_news_api(self) -> bool:
        return bool(self.news_api_key.strip())

    @property
    def has_serp_api(self) -> bool:
        return bool(self.serp_api_key.strip())

    @property
    def has_google_maps(self) -> bool:
        return bool(self.google_maps_api_key.strip())


def get_settings() -> Settings:
    """Load current runtime settings from environment variables."""
    load_dotenv(override=False)
    return Settings(
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        news_api_key=os.getenv("NEWS_API_KEY", "").strip(),
        serp_api_key=os.getenv("SERP_API_KEY", "").strip(),
        google_maps_api_key=os.getenv("GOOGLE_MAPS_API_KEY", "").strip(),
        default_model=os.getenv("DEFAULT_MODEL", "gpt-4o").strip() or "gpt-4o",
        cache_ttl_seconds=int(os.getenv("CACHE_TTL_SECONDS", "3600")),
        request_timeout_seconds=int(os.getenv("REQUEST_TIMEOUT_SECONDS", "15")),
        db_path=Path(os.getenv("RESEARCH_DB_PATH", str(DEFAULT_DB_PATH))),
    )


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost for a run based on token counts."""
    pricing = MODEL_PRICING_PER_1M.get(model, MODEL_PRICING_PER_1M["gpt-4o"])
    return round(
        (prompt_tokens / 1_000_000) * pricing["input"]
        + (completion_tokens / 1_000_000) * pricing["output"],
        5,
    )

