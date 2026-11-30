"""Production market research tools with live APIs, timeouts, caching, and citations."""

from __future__ import annotations

import json
import logging
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional
from urllib.parse import quote_plus

import googlemaps
import nltk
import requests
import yfinance as yf
from langchain_core.tools import tool
from nltk.sentiment import SentimentIntensityAnalyzer
from serpapi import GoogleSearch

from config import get_settings
from tools.context import cached_tool_call, get_llm, record_citation

logger = logging.getLogger(__name__)

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )
}

_SIA_INSTANCE: Optional[SentimentIntensityAnalyzer] = None


def _get_sentiment_analyzer() -> Optional[SentimentIntensityAnalyzer]:
    """Lazily initialize VADER sentiment analyzer without failing offline."""
    global _SIA_INSTANCE
    if _SIA_INSTANCE is not None:
        return _SIA_INSTANCE
    try:
        nltk.data.find("sentiment/vader_lexicon.zip")
    except LookupError:
        try:
            nltk.download("vader_lexicon", quiet=True)
        except Exception as exc:
            logger.warning("Could not download vader_lexicon: %s", exc)
            return None
    try:
        _SIA_INSTANCE = SentimentIntensityAnalyzer()
    except Exception as exc:
        logger.warning("Failed to initialize SentimentIntensityAnalyzer: %s", exc)
        _SIA_INSTANCE = None
    return _SIA_INSTANCE


def _get_google_maps_client() -> Optional[googlemaps.Client]:
    """Lazily initialize Google Maps client when API key is configured."""
    settings = get_settings()
    if not settings.has_google_maps:
        return None
    try:
        return googlemaps.Client(
            key=settings.google_maps_api_key,
            requests_kwargs={"timeout": settings.request_timeout_seconds},
        )
    except Exception as exc:
        logger.warning("Error initializing Google Maps client: %s", exc)
        return None


def _resolve_yahoo_ticker(company_or_ticker: str) -> Optional[str]:
    """Resolve a company name or symbol to a Yahoo Finance ticker symbol."""
    cleaned = company_or_ticker.strip()
    if not cleaned:
        return None

    # If user already passed a clean uppercase ticker like NFLX or AAPL
    if re.fullmatch(r"[A-Z]{1,5}(?:\.[A-Z]{1,2})?", cleaned):
        return cleaned

    settings = get_settings()
    try:
        resp = requests.get(
            "https://query2.finance.yahoo.com/v1/finance/search",
            params={"q": cleaned, "quotesCount": 5, "newsCount": 0},
            headers=DEFAULT_HEADERS,
            timeout=settings.request_timeout_seconds,
        )
        if resp.status_code == 200:
            quotes = resp.json().get("quotes", [])
            for q in quotes:
                if q.get("quoteType") in ("EQUITY", "ETF") and q.get("symbol"):
                    return q["symbol"]
    except Exception as exc:
        logger.debug("Yahoo ticker search failed for %s: %s", cleaned, exc)
    return None


def _fetch_yahoo_finance_profile(company_name: str) -> Optional[Dict[str, Any]]:
    """Fetch public company fundamentals from Yahoo Finance."""
    symbol = _resolve_yahoo_ticker(company_name)
    if not symbol:
        return None

    try:
        ticker = yf.Ticker(symbol)
        info = ticker.info or {}
        if not (info.get("longName") or info.get("shortName")):
            return None

        # Verify resolved entity matches query loosely to avoid wrong ticker collisions
        resolved_name = (info.get("longName") or info.get("shortName") or "").lower()
        query_tokens = [t for t in re.split(r"\W+", company_name.lower()) if len(t) > 2]
        if query_tokens and symbol.lower() != company_name.strip().lower():
            if not any(tok in resolved_name for tok in query_tokens):
                return None

        hist = ticker.history(period="1y")
        pct_change_1y = None
        if not hist.empty and len(hist) >= 2:
            start_close = float(hist["Close"].iloc[0])
            end_close = float(hist["Close"].iloc[-1])
            if start_close > 0:
                pct_change_1y = round(((end_close - start_close) / start_close) * 100, 2)

        quote_url = f"https://finance.yahoo.com/quote/{symbol}"
        record_citation(
            title=f"{info.get('longName', company_name)} ({symbol}) Financials",
            provider="Yahoo Finance",
            url=quote_url,
            snippet=f"Sector: {info.get('sector', 'N/A')}, Market Cap: {info.get('marketCap', 'N/A')}",
            is_live_data=True,
        )

        return {
            "name": info.get("longName") or info.get("shortName") or company_name,
            "data_source": "yahoo_finance",
            "is_public": True,
            "ticker": symbol,
            "sector": info.get("sector", "Unknown"),
            "industry": info.get("industry", "Unknown"),
            "description": info.get("longBusinessSummary", ""),
            "website": info.get("website", quote_url),
            "market_cap": info.get("marketCap"),
            "revenue": info.get("totalRevenue"),
            "profit_margin": info.get("profitMargins"),
            "operating_margin": info.get("operatingMargins"),
            "revenue_growth": info.get("revenueGrowth"),
            "pe_ratio": info.get("trailingPE"),
            "employees": info.get("fullTimeEmployees"),
            "stock_change_1y_pct": pct_change_1y,
            "headquarters": ", ".join(
                p for p in [info.get("city"), info.get("state"), info.get("country")] if p
            ),
        }
    except Exception as exc:
        logger.debug("Yahoo Finance lookup error for %s: %s", company_name, exc)
        return None


def _fetch_google_news_rss(query: str, max_items: int = 6) -> List[Dict[str, str]]:
    """Fetch reliable Google News RSS headlines without brittle HTML scraping."""
    settings = get_settings()
    url = f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"
    articles: List[Dict[str, str]] = []
    try:
        resp = requests.get(
            url, headers=DEFAULT_HEADERS, timeout=settings.request_timeout_seconds
        )
        if resp.status_code != 200:
            return []
        root = ET.fromstring(resp.text)
        for item in root.findall(".//item")[:max_items]:
            title = (item.findtext("title") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_date = (item.findtext("pubDate") or "").strip()
            source_el = item.find("source")
            source = source_el.text.strip() if source_el is not None and source_el.text else "Google News"
            if title:
                articles.append(
                    {
                        "title": title,
                        "source": source,
                        "published": pub_date,
                        "url": link,
                        "snippet": title,
                    }
                )
    except Exception as exc:
        logger.debug("Google News RSS error for %s: %s", query, exc)
    return articles


def _replay_citations(citations: List[Dict[str, Any]]) -> None:
    """Replay serialized citations into the active run scope (safe across cache hits)."""
    for item in citations:
        record_citation(
            title=item.get("title", ""),
            provider=item.get("provider", "Unknown"),
            url=item.get("url", ""),
            snippet=item.get("snippet", ""),
            is_live_data=bool(item.get("is_live_data", True)),
        )


def get_company_data(company_name: str, location: Optional[str] = None) -> Dict[str, Any]:
    """Retrieve company profile from Yahoo Finance, Google Maps, SerpAPI, or AI fallback."""

    def _fetch() -> Dict[str, Any]:
        settings = get_settings()
        company_data: Dict[str, Any] = {"name": company_name, "data_source": None, "_citations": []}

        # 1. Public company check via Yahoo Finance
        yf_profile = _fetch_yahoo_finance_profile(company_name)
        if yf_profile:
            yf_profile["_citations"] = [
                {
                    "title": f"{yf_profile.get('name', company_name)} ({yf_profile.get('ticker', '')}) Financials",
                    "provider": "Yahoo Finance",
                    "url": f"https://finance.yahoo.com/quote/{yf_profile.get('ticker', '')}",
                    "snippet": f"Sector: {yf_profile.get('sector', 'N/A')}, Market Cap: {yf_profile.get('market_cap', 'N/A')}",
                    "is_live_data": True,
                }
            ]
            return yf_profile

        # 2. Local business check via Google Maps
        gmaps = _get_google_maps_client()
        if gmaps:
            try:
                input_text = f"{company_name} {location}" if location else company_name
                places_result = gmaps.find_place(
                    input=input_text,
                    input_type="textquery",
                    fields=["place_id", "name", "formatted_address", "rating", "user_ratings_total"],
                )
                if places_result.get("status") == "OK" and places_result.get("candidates"):
                    place_id = places_result["candidates"][0]["place_id"]
                    place_details = gmaps.place(
                        place_id=place_id,
                        fields=[
                            "name",
                            "rating",
                            "formatted_address",
                            "formatted_phone_number",
                            "website",
                            "opening_hours",
                            "user_ratings_total",
                            "url",
                        ],
                    )
                    if place_details.get("status") == "OK":
                        details = place_details["result"]
                        reviews_count = details.get("user_ratings_total") or 0
                        est_size = (
                            "Large local business"
                            if reviews_count > 1000
                            else "Medium local business"
                            if reviews_count > 200
                            else "Small local business"
                        )
                        company_data.update(
                            {
                                "data_source": "google_maps",
                                "is_public": False,
                                "address": details.get("formatted_address", ""),
                                "phone": details.get("formatted_phone_number", ""),
                                "rating": details.get("rating"),
                                "reviews_count": reviews_count,
                                "website": details.get("website", ""),
                                "hours": details.get("opening_hours", {}).get("weekday_text", []),
                                "place_id": place_id,
                                "estimated_size": est_size,
                                "_citations": [
                                    {
                                        "title": f"{details.get('name', company_name)} (Google Maps)",
                                        "provider": "Google Maps",
                                        "url": details.get("url", ""),
                                        "snippet": f"Rating {details.get('rating', 'N/A')}/5 across {reviews_count} reviews",
                                        "is_live_data": True,
                                    }
                                ],
                            }
                        )
                        return company_data
            except Exception as exc:
                logger.warning("Google Maps lookup failed for %s: %s", company_name, exc)

        # 3. Web search via SerpAPI
        if settings.has_serp_api:
            try:
                search_query = f"{company_name} company {location}".strip()
                search_results = GoogleSearch(
                    {"engine": "google", "q": search_query, "api_key": settings.serp_api_key}
                ).get_dict()

                if "knowledge_graph" in search_results:
                    kg = search_results["knowledge_graph"]
                    attrs = {k.lower(): v for k, v in kg.get("attributes", {}).items()}
                    company_data.update(
                        {
                            "data_source": "knowledge_graph",
                            "is_public": False,
                            "description": kg.get("description", ""),
                            "website": kg.get("website", ""),
                            "type": kg.get("type", ""),
                            "founded": kg.get("founded", ""),
                            "headquarters": attrs.get("headquarters", ""),
                            "leadership": attrs.get("ceo") or attrs.get("founder", ""),
                            "revenue_text": attrs.get("revenue", ""),
                            "employees_text": attrs.get("employees", ""),
                            "_citations": [
                                {
                                    "title": f"{company_name} Knowledge Graph",
                                    "provider": "SerpAPI",
                                    "url": kg.get("website", ""),
                                    "snippet": kg.get("description", ""),
                                    "is_live_data": True,
                                }
                            ],
                        }
                    )
                    return company_data

                for result in search_results.get("organic_results", []):
                    if company_name.lower() in result.get("title", "").lower():
                        company_data.update(
                            {
                                "data_source": "web_search",
                                "is_public": False,
                                "description": result.get("snippet", ""),
                                "website": result.get("link", ""),
                                "_citations": [
                                    {
                                        "title": result.get("title", company_name),
                                        "provider": "SerpAPI",
                                        "url": result.get("link", ""),
                                        "snippet": result.get("snippet", ""),
                                        "is_live_data": True,
                                    }
                                ],
                            }
                        )
                        return company_data
            except Exception as exc:
                logger.warning("SerpAPI lookup failed for %s: %s", company_name, exc)

        # 4. Wikipedia REST summary fallback for well-known organizations
        try:
            wiki_url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote_plus(company_name)}"
            resp = requests.get(
                wiki_url, headers=DEFAULT_HEADERS, timeout=settings.request_timeout_seconds
            )
            if resp.status_code == 200:
                data = resp.json()
                extract = data.get("extract", "")
                if extract and data.get("type") == "standard":
                    page_url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
                    company_data.update(
                        {
                            "data_source": "wikipedia",
                            "is_public": False,
                            "description": extract,
                            "website": page_url,
                            "_citations": [
                                {
                                    "title": data.get("title", company_name),
                                    "provider": "Wikipedia",
                                    "url": page_url,
                                    "snippet": extract[:240],
                                    "is_live_data": True,
                                }
                            ],
                        }
                    )
                    return company_data
        except Exception as exc:
            logger.debug("Wikipedia fallback failed for %s: %s", company_name, exc)

        # 5. Controlled AI estimation fallback (explicitly tagged as AI synthesis)
        company_data.update({"data_source": "ai_estimation", "is_public": False})
        try:
            llm = get_llm(temperature=0.1)
            prompt = (
                f'Provide concise business intelligence for "{company_name}"'
                f'{f" in {location}" if location else ""}. '
                "Return valid JSON with keys: description, industry, sector, size."
            )
            raw = llm.invoke(prompt).content.strip()
            raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
            company_data.update(json.loads(raw))
        except Exception as exc:
            logger.debug("AI estimation fallback partial for %s: %s", company_name, exc)
            company_data.setdefault(
                "description", f"Profile synthesized for {company_name}."
            )
        company_data["_citations"] = [
            {
                "title": f"{company_name} Profile (Estimated)",
                "provider": "AI Synthesis",
                "snippet": str(company_data.get("description", ""))[:200],
                "is_live_data": False,
            }
        ]
        return company_data

    result = cached_tool_call(
        "get_company_data",
        {"company_name": company_name.lower(), "location": (location or "").lower()},
        _fetch,
    )
    _replay_citations(result.get("_citations", []))
    return {k: v for k, v in result.items() if k != "_citations"}


@tool
def search_news(query: str) -> str:
    """Search recent news articles and extract key market trends for a research query."""
    logger.info("Searching news for: %s", query)

    def _run() -> Dict[str, Any]:
        settings = get_settings()
        articles: List[Dict[str, str]] = []
        provider = None

        # 1. NewsAPI
        if settings.has_news_api:
            try:
                resp = requests.get(
                    "https://newsapi.org/v2/everything",
                    params={
                        "q": query,
                        "sortBy": "relevancy",
                        "pageSize": 6,
                        "apiKey": settings.news_api_key,
                    },
                    timeout=settings.request_timeout_seconds,
                )
                if resp.status_code == 200:
                    for art in resp.json().get("articles", [])[:6]:
                        articles.append(
                            {
                                "title": art.get("title") or "Untitled",
                                "source": (art.get("source") or {}).get("name", "NewsAPI"),
                                "published": (art.get("publishedAt") or "").split("T")[0],
                                "snippet": art.get("description") or "",
                                "url": art.get("url") or "",
                            }
                        )
                    if articles:
                        provider = "NewsAPI"
            except Exception as exc:
                logger.warning("NewsAPI error: %s", exc)

        # 2. SerpAPI Google News
        if not articles and settings.has_serp_api:
            try:
                res = GoogleSearch(
                    {"engine": "google_news", "q": query, "api_key": settings.serp_api_key}
                ).get_dict()
                for art in res.get("news_results", [])[:6]:
                    src = art.get("source")
                    if isinstance(src, dict):
                        src = src.get("name", "Google News")
                    articles.append(
                        {
                            "title": art.get("title") or "Untitled",
                            "source": str(src or "Google News"),
                            "published": art.get("date") or "",
                            "snippet": art.get("snippet") or "",
                            "url": art.get("link") or "",
                        }
                    )
                if articles:
                    provider = "SerpAPI"
            except Exception as exc:
                logger.warning("SerpAPI news error: %s", exc)

        # 3. Reliable Google News RSS fallback
        if not articles:
            articles = _fetch_google_news_rss(query, max_items=6)
            if articles:
                provider = "Google News RSS"

        if articles and provider:
            summary_lines = [f"Found {len(articles)} recent articles about '{query}' ({provider}):\n"]
            for i, art in enumerate(articles, 1):
                summary_lines.append(
                    f"{i}. **{art['title']}** ({art['source']}, {art['published']})\n"
                    f"   {art['snippet']}\n   URL: {art['url']}\n"
                )
            text_block = "\n".join(summary_lines)
            try:
                llm = get_llm(temperature=0.1)
                trends = llm.invoke(
                    f"Based on these articles about {query}, extract 4 concrete market trends "
                    f"with impact level (High/Medium/Low):\n\n{text_block}"
                ).content
                text_block += f"\n### Key Market Trends\n{trends}"
            except Exception as exc:
                logger.warning("Trend extraction LLM error: %s", exc)
            return {"text": text_block, "articles": articles, "provider": provider, "live": True}

        # 4. AI synthesis fallback
        try:
            llm = get_llm(temperature=0.2)
            fallback_text = llm.invoke(
                f"Provide an analytical market trends briefing for '{query}', covering recent "
                "industry shifts, new entrants, demand drivers, and regulatory developments. "
                "Explicitly note that live news feeds returned no results."
            ).content
        except Exception as exc:
            fallback_text = f"Unable to fetch news for '{query}': {exc}"
        return {
            "text": fallback_text,
            "articles": [{"title": f"Market Trends Synthesis: {query}", "url": "", "snippet": fallback_text[:200]}],
            "provider": "AI Synthesis",
            "live": False,
        }

    payload = cached_tool_call("search_news", {"query": query.lower()}, _run)
    for art in payload.get("articles", [])[:5]:
        record_citation(
            title=art.get("title", query),
            provider=payload.get("provider", "News"),
            url=art.get("url", ""),
            snippet=art.get("snippet", ""),
            is_live_data=bool(payload.get("live", True)),
        )
    return payload["text"]


@tool
def web_research_search(query: str) -> str:
    """Search the web for industry benchmarks, reports, regulations, and competitor facts."""
    logger.info("Running web research search: %s", query)

    def _run() -> Dict[str, Any]:
        settings = get_settings()
        results_list: List[Dict[str, str]] = []
        provider = None

        if settings.has_serp_api:
            try:
                res = GoogleSearch(
                    {"engine": "google", "q": query, "api_key": settings.serp_api_key, "num": 6}
                ).get_dict()
                for item in res.get("organic_results", [])[:6]:
                    results_list.append(
                        {
                            "title": item.get("title", ""),
                            "url": item.get("link", ""),
                            "snippet": item.get("snippet", ""),
                        }
                    )
                if results_list:
                    provider = "SerpAPI"
            except Exception as exc:
                logger.warning("SerpAPI web search error: %s", exc)

        if not results_list:
            try:
                resp = requests.get(
                    "https://api.duckduckgo.com/",
                    params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
                    headers=DEFAULT_HEADERS,
                    timeout=settings.request_timeout_seconds,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("AbstractText"):
                        results_list.append(
                            {
                                "title": data.get("Heading") or query,
                                "url": data.get("AbstractURL") or "",
                                "snippet": data["AbstractText"],
                            }
                        )
                    for topic in data.get("RelatedTopics", [])[:5]:
                        if isinstance(topic, dict) and topic.get("Text"):
                            results_list.append(
                                {
                                    "title": topic["Text"][:80],
                                    "url": topic.get("FirstURL", ""),
                                    "snippet": topic["Text"],
                                }
                            )
                    if results_list:
                        provider = "DuckDuckGo"
            except Exception as exc:
                logger.debug("DuckDuckGo search error: %s", exc)

        if results_list and provider:
            lines = [f"Web research results for '{query}' ({provider}):\n"]
            for idx, r in enumerate(results_list, 1):
                lines.append(f"{idx}. **{r['title']}**\n   {r['snippet']}\n   URL: {r['url']}\n")
            return {"text": "\n".join(lines), "results": results_list, "provider": provider, "live": True}

        return {
            "text": f"No live web snippets available for '{query}'. Proceed using domain analysis.",
            "results": [],
            "provider": "AI Synthesis",
            "live": False,
        }

    payload = cached_tool_call("web_research_search", {"query": query.lower()}, _run)
    for r in payload.get("results", [])[:5]:
        record_citation(
            title=r.get("title", query),
            provider=payload.get("provider", "Web"),
            url=r.get("url", ""),
            snippet=r.get("snippet", ""),
            is_live_data=bool(payload.get("live", False)),
        )
    return payload["text"]


@tool
def analyze_competitors(
    company_name: str, competitors: List[str], location: Optional[str] = None
) -> str:
    """Analyze the competitive landscape for a company using public financial, local, and web data."""
    logger.info("Analyzing competitors for %s: %s (location=%s)", company_name, competitors, location)

    main_data = get_company_data(company_name, location)
    comp_data = {comp: get_company_data(comp, location) for comp in competitors}

    lines = [f"# Competitive Analysis: {company_name} vs. Competitors\n"]
    lines.append(f"## Primary Entity: {company_name} (Source: {main_data.get('data_source')})\n")
    if main_data.get("description"):
        lines.append(f"{main_data['description']}\n")

    all_entities = [(company_name, main_data)] + list(comp_data.items())
    public_rows = [(n, d) for n, d in all_entities if d.get("is_public")]
    local_rows = [(n, d) for n, d in all_entities if d.get("data_source") == "google_maps"]

    if public_rows:
        lines.append("### Public Financial Benchmark\n")
        lines.append("| Company | Ticker | Market Cap | Revenue | Profit Margin | 1Y Stock |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for name, d in public_rows:
            mc = f"${d['market_cap'] / 1e9:.2f}B" if d.get("market_cap") else "N/A"
            rev = f"${d['revenue'] / 1e9:.2f}B" if d.get("revenue") else "N/A"
            pm = f"{d['profit_margin'] * 100:.1f}%" if d.get("profit_margin") is not None else "N/A"
            chg = f"{d['stock_change_1y_pct']:+.1f}%" if d.get("stock_change_1y_pct") is not None else "N/A"
            lines.append(f"| {name} | {d.get('ticker', 'N/A')} | {mc} | {rev} | {pm} | {chg} |")
        lines.append("")

    if local_rows:
        lines.append("### Local Market Benchmark (Google Maps)\n")
        lines.append("| Business | Rating | Reviews | Estimated Size | Address |")
        lines.append("| --- | --- | --- | --- | --- |")
        for name, d in local_rows:
            rating = f"{d['rating']}/5" if d.get("rating") else "N/A"
            revs = f"{d['reviews_count']:,}" if d.get("reviews_count") is not None else "N/A"
            lines.append(
                f"| {name} | {rating} | {revs} | {d.get('estimated_size', 'N/A')} | {d.get('address', 'N/A')} |"
            )
        lines.append("")

    lines.append("## Competitor Profiles & Positioning\n")
    try:
        llm = get_llm(temperature=0.1)
        synthesis_prompt = (
            f"Analyze {company_name} against competitors {competitors}"
            f"{f' in {location}' if location else ''}.\n"
            f"Primary data: {json.dumps(main_data, default=str)[:2000]}\n"
            f"Competitor data: {json.dumps(comp_data, default=str)[:4000]}\n"
            "Provide concise positioning, strengths, weaknesses, and threat score (1-10) for each competitor."
        )
        lines.append(llm.invoke(synthesis_prompt).content)
    except Exception as exc:
        logger.warning("Competitive synthesis fallback: %s", exc)
        for comp, d in comp_data.items():
            lines.append(f"### {comp}\n- Source: {d.get('data_source')}\n- {d.get('description', '')}\n")

    return "\n".join(lines)


@tool
def financial_market_benchmark(companies: List[str]) -> str:
    """Fetch live public market financial benchmarks (Market Cap, Revenue, Margins, P/E, 1Y Return)."""
    logger.info("Fetching financial market benchmark for: %s", companies)
    profiles = []
    for name in companies[:8]:
        prof = _fetch_yahoo_finance_profile(name)
        if prof:
            profiles.append(prof)

    if not profiles:
        return (
            "No public equities matched on Yahoo Finance for the requested entities "
            "(they may be private or local businesses)."
        )

    lines = [
        "### Public Market Financial Benchmark (Yahoo Finance)\n",
        "| Company | Ticker | Market Cap | Revenue | Profit Margin | Rev Growth | P/E | 1Y Return |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for p in profiles:
        mc = f"${p['market_cap'] / 1e9:.2f}B" if p.get("market_cap") else "N/A"
        rev = f"${p['revenue'] / 1e9:.2f}B" if p.get("revenue") else "N/A"
        pm = f"{p['profit_margin'] * 100:.1f}%" if p.get("profit_margin") is not None else "N/A"
        rg = f"{p['revenue_growth'] * 100:.1f}%" if p.get("revenue_growth") is not None else "N/A"
        pe = f"{p['pe_ratio']:.1f}" if p.get("pe_ratio") is not None else "N/A"
        chg = f"{p['stock_change_1y_pct']:+.1f}%" if p.get("stock_change_1y_pct") is not None else "N/A"
        lines.append(f"| {p['name']} | {p['ticker']} | {mc} | {rev} | {pm} | {rg} | {pe} | {chg} |")

    return "\n".join(lines)


@tool
def consumer_sentiment_analysis(product: str, location: Optional[str] = None) -> str:
    """Analyze consumer sentiment, pain points, and review themes for a product or service."""
    logger.info("Analyzing consumer sentiment for %s (location=%s)", product, location)

    def _run() -> Dict[str, Any]:
        settings = get_settings()
        reviews: List[Dict[str, Any]] = []
        sources: List[str] = []
        collected_citations: List[Dict[str, Any]] = []

        # 1. Google Maps Reviews for local services/businesses
        gmaps = _get_google_maps_client()
        if gmaps:
            try:
                query = f"{product} {location}".strip() if location else product
                places_result = gmaps.places(query)
                if places_result.get("status") == "OK" and places_result.get("results"):
                    sources.append("Google Maps")
                    for place in places_result["results"][:3]:
                        details = gmaps.place(place_id=place["place_id"])
                        if details.get("status") == "OK":
                            for rev in details["result"].get("reviews", []):
                                reviews.append(
                                    {
                                        "text": rev.get("text", ""),
                                        "rating": rev.get("rating"),
                                        "source": place.get("name", "Google Maps"),
                                    }
                                )
                            collected_citations.append(
                                {
                                    "title": f"{place.get('name', product)} Customer Reviews",
                                    "provider": "Google Maps",
                                    "url": details["result"].get("url", ""),
                                    "snippet": f"{len(details['result'].get('reviews', []))} customer reviews analyzed",
                                    "is_live_data": True,
                                }
                            )
            except Exception as exc:
                logger.warning("Google Maps reviews error: %s", exc)

        # 2. SerpAPI snippets for broader product sentiment
        if len(reviews) < 8 and settings.has_serp_api:
            try:
                q = f"{product} customer reviews pros cons {location or ''}".strip()
                res = GoogleSearch({"engine": "google", "q": q, "api_key": settings.serp_api_key}).get_dict()
                for item in res.get("organic_results", [])[:6]:
                    snippet = item.get("snippet", "")
                    if len(snippet) > 30:
                        reviews.append(
                            {
                                "text": snippet,
                                "rating": None,
                                "source": "Web Reviews",
                            }
                        )
                        collected_citations.append(
                            {
                                "title": item.get("title", product),
                                "provider": "SerpAPI",
                                "url": item.get("link", ""),
                                "snippet": snippet,
                                "is_live_data": True,
                            }
                        )
                if res.get("organic_results"):
                    sources.append("SerpAPI")
            except Exception as exc:
                logger.warning("SerpAPI sentiment search error: %s", exc)

        # 3. Google News RSS discussion fallback
        if len(reviews) < 4:
            rss_items = _fetch_google_news_rss(f"{product} reviews consumer feedback", max_items=5)
            for item in rss_items:
                reviews.append({"text": item["title"], "rating": None, "source": item["source"]})
                collected_citations.append(
                    {
                        "title": item["title"],
                        "provider": "Google News RSS",
                        "url": item["url"],
                        "snippet": item["title"],
                        "is_live_data": True,
                    }
                )
            if rss_items:
                sources.append("Google News RSS")

        sia = _get_sentiment_analyzer()
        pos, neu, neg = 0, 0, 0
        pos_phrases, neg_phrases = [], []

        for rev in reviews:
            txt = (rev.get("text") or "").strip()
            if len(txt) < 10:
                continue
            rating = rev.get("rating")
            if rating is not None:
                if rating >= 4:
                    pos += 1
                elif rating <= 2:
                    neg += 1
                else:
                    neu += 1
            elif sia is not None:
                score = sia.polarity_scores(txt)["compound"]
                if score >= 0.05:
                    pos += 1
                elif score <= -0.05:
                    neg += 1
                else:
                    neu += 1
            else:
                neu += 1

            if sia is not None:
                for sent in re.split(r"[.!?]+", txt):
                    sent = sent.strip()
                    if 12 <= len(sent) <= 180:
                        sc = sia.polarity_scores(sent)["compound"]
                        if sc >= 0.35:
                            pos_phrases.append(sent)
                        elif sc <= -0.25:
                            neg_phrases.append(sent)

        total = pos + neu + neg
        if total > 0:
            pos_pct = round((pos / total) * 100, 1)
            neu_pct = round((neu / total) * 100, 1)
            neg_pct = round((neg / total) * 100, 1)

            llm = get_llm(temperature=0.1)
            theme_prompt = (
                f"Summarize consumer sentiment for '{product}' based on {total} live review signals "
                f"(Positive: {pos_pct}%, Neutral: {neu_pct}%, Negative: {neg_pct}%).\n"
                f"Positive samples: {pos_phrases[:10]}\nNegative samples: {neg_phrases[:10]}\n"
                "Provide: Key Positive Themes, Key Negative Themes/Pain Points, and Target Buyer Personas."
            )
            themes_md = llm.invoke(theme_prompt).content
            report = (
                f"# Consumer Sentiment Analysis: {product}\n\n"
                f"**Sample Size**: {total} review signals | **Sources**: {', '.join(dict.fromkeys(sources))}\n\n"
                f"- **Positive**: {pos_pct}%\n- **Neutral**: {neu_pct}%\n- **Negative**: {neg_pct}%\n\n"
                f"{themes_md}"
            )
            return {"text": report, "citations": collected_citations}

        # Fallback to AI estimation when no review signals are found
        llm = get_llm(temperature=0.2)
        collected_citations.append(
            {
                "title": f"Consumer Sentiment Synthesis: {product}",
                "provider": "AI Synthesis",
                "snippet": "Estimated consumer sentiment distribution and buyer pain points",
                "is_live_data": False,
            }
        )
        ai_report = llm.invoke(
            f"Create a structured consumer sentiment analysis for '{product}'"
            f"{f' in {location}' if location else ''}. Include estimated Positive/Neutral/Negative %, "
            "key positive drivers, key pain points, buyer personas, and note clearly that this is "
            "an AI-synthesized assessment due to limited public review feeds."
        ).content
        return {"text": ai_report, "citations": collected_citations}

    payload = cached_tool_call(
        "consumer_sentiment_analysis",
        {"product": product.lower(), "location": (location or "").lower()},
        _run,
    )
    _replay_citations(payload.get("citations", []))
    return payload["text"]


@tool
def market_size_estimation(
    industry: str, region: str = "global", include_local: bool = False
) -> str:
    """Estimate TAM/SAM, CAGR, 5-year projection, and regional shares for an industry and region."""
    logger.info("Estimating market size for %s in %s (include_local=%s)", industry, region, include_local)

    def _run() -> Dict[str, Any]:
        settings = get_settings()
        snippets: List[str] = []
        market_sizes: List[float] = []
        growth_rates: List[float] = []
        source_label = "AI Synthesis"
        collected_citations: List[Dict[str, Any]] = []

        def _extract_numbers(text: str) -> None:
            for val_str, unit in re.findall(
                r"\$?\s*(\d+(?:\.\d+)?)\s*(billion|million|trillion)", text, re.IGNORECASE
            ):
                val = float(val_str)
                u = unit.lower()
                if u == "million":
                    val /= 1000.0
                elif u == "trillion":
                    val *= 1000.0
                if 0.01 <= val <= 50000:
                    market_sizes.append(val)
            for rate_str in re.findall(r"(\d+(?:\.\d+)?)\s*%\s*(?:CAGR|growth)?", text, re.IGNORECASE):
                rate = float(rate_str)
                if 0.5 <= rate <= 45.0:
                    growth_rates.append(rate)

        if settings.has_serp_api:
            try:
                res = GoogleSearch(
                    {
                        "engine": "google",
                        "q": f"{industry} market size {region} CAGR billion report",
                        "api_key": settings.serp_api_key,
                    }
                ).get_dict()
                for item in res.get("organic_results", [])[:8]:
                    snippet = item.get("snippet", "")
                    if snippet:
                        snippets.append(snippet)
                        _extract_numbers(snippet)
                        collected_citations.append(
                            {
                                "title": item.get("title", f"{industry} Market Report"),
                                "provider": "SerpAPI",
                                "url": item.get("link", ""),
                                "snippet": snippet,
                                "is_live_data": True,
                            }
                        )
                if snippets:
                    source_label = "SerpAPI"
            except Exception as exc:
                logger.warning("SerpAPI market sizing error: %s", exc)

        if not snippets:
            for item in _fetch_google_news_rss(f"{industry} market size CAGR {region}", max_items=6):
                snippets.append(item["title"])
                _extract_numbers(item["title"])
                collected_citations.append(
                    {
                        "title": item["title"],
                        "provider": "Google News RSS",
                        "url": item["url"],
                        "snippet": item["title"],
                        "is_live_data": True,
                    }
                )
            if snippets:
                source_label = "Google News RSS"

        def _iqr_median(values: List[float]) -> Optional[float]:
            if not values:
                return None
            vals = sorted(values)
            if len(vals) >= 4:
                q1 = vals[len(vals) // 4]
                q3 = vals[(3 * len(vals)) // 4]
                iqr = q3 - q1
                filtered = [v for v in vals if (q1 - 1.5 * iqr) <= v <= (q3 + 1.5 * iqr)]
                if filtered:
                    vals = filtered
            return vals[len(vals) // 2]

        median_size = _iqr_median(market_sizes)
        median_growth = _iqr_median(growth_rates)

        lines = [f"# Market Size Analysis: {industry} ({region})\n", f"*Primary Signal Source: {source_label}*\n"]
        if median_size is not None:
            lines.append(f"- **Estimated Current Market Size (TAM)**: ${median_size:.2f} billion")
        if median_growth is not None:
            lines.append(f"- **Estimated Annual Growth Rate (CAGR)**: {median_growth:.1f}%")
        if median_size is not None and median_growth is not None:
            projected = median_size * ((1 + median_growth / 100.0) ** 5)
            lines.append(f"- **Projected 5-Year Market Size**: ${projected:.2f} billion")
        lines.append("")

        if include_local and region.lower() == "global":
            lines.append("## Regional Market Breakdown\n")
            lines.append("Estimate regional shares for North America, Europe, Asia Pacific, Latin America, and MEA in the synthesis below.\n")

        llm = get_llm(temperature=0.1)
        synthesis = llm.invoke(
            f"Provide a data-driven market sizing breakdown for '{industry}' in '{region}'.\n"
            f"Observed numeric anchors: TAM=${median_size}B, CAGR={median_growth}%.\n"
            f"Snippets: {snippets[:6]}\n"
            "Include: TAM, SAM, SOM estimates (with clear assumptions), 5-year annual projection table, "
            "regional market share %, key growth drivers, and major barriers/challenges."
        ).content
        lines.append(synthesis)

        if median_size is None and median_growth is None:
            collected_citations.append(
                {
                    "title": f"Market Size Estimation: {industry} ({region})",
                    "provider": "AI Synthesis",
                    "snippet": "Bottom-up / top-down AI market sizing estimate",
                    "is_live_data": False,
                }
            )

        return {"text": "\n".join(lines), "citations": collected_citations}

    payload = cached_tool_call(
        "market_size_estimation",
        {"industry": industry.lower(), "region": region.lower(), "include_local": include_local},
        _run,
    )
    _replay_citations(payload.get("citations", []))
    return payload["text"]


@tool
def swot_analysis(company_name: str, location: Optional[str] = None) -> Dict[str, List[str]]:
    """Perform a structured SWOT analysis for a company using company, news, and local competitor data."""
    logger.info("Performing SWOT analysis for %s (location=%s)", company_name, location)

    company_data = get_company_data(company_name, location)
    try:
        news = search_news.invoke({"query": f"{company_name} market strategy"})
        company_data["recent_news"] = news[:1200]
    except Exception as exc:
        logger.warning("SWOT news fetch failed for %s: %s", company_name, exc)

    gmaps = _get_google_maps_client()
    if location and gmaps:
        try:
            places_result = gmaps.places(f"{company_name} {location}")
            if places_result.get("status") == "OK" and places_result.get("results"):
                place = places_result["results"][0]
                btype = next(
                    (t for t in place.get("types", []) if t not in ("point_of_interest", "establishment")),
                    None,
                )
                if btype:
                    nearby = gmaps.places_nearby(
                        location=place["geometry"]["location"], radius=5000, type=btype
                    )
                    if nearby.get("status") == "OK":
                        company_data["local_competitors"] = [
                            p.get("name")
                            for p in nearby.get("results", [])
                            if p.get("name") and p.get("name") != company_name
                        ][:5]
        except Exception as exc:
            logger.warning("Local competitor lookup failed in SWOT: %s", exc)

    try:
        llm = get_llm(temperature=0.1)
        prompt = (
            f"Perform a rigorous SWOT analysis for '{company_name}'"
            f"{f' in {location}' if location else ''} using this context:\n"
            f"{json.dumps(company_data, default=str)[:3500]}\n\n"
            "Return ONLY valid JSON with keys: Strengths, Weaknesses, Opportunities, Threats, "
            "each containing 4-5 specific, actionable bullet strings."
        )
        raw = llm.invoke(prompt).content.strip()
        raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
        swot = json.loads(raw)
        for key in ("Strengths", "Weaknesses", "Opportunities", "Threats"):
            swot.setdefault(key, [])
        return swot
    except Exception as exc:
        logger.error("SWOT JSON parsing failed: %s", exc)
        return {
            "Strengths": [f"Established positioning for {company_name}", "Differentiated core offering"],
            "Weaknesses": ["Scaling customer acquisition cost", "Operational resource constraints"],
            "Opportunities": ["Adjacent segment expansion", "AI and automation efficiencies"],
            "Threats": ["Intensifying competition", "Macroeconomic and regulatory shifts"],
        }


@tool
def porters_five_forces_analysis(industry: str, region: str = "global") -> str:
    """Evaluate industry attractiveness using Porter's Five Forces (1-5 scoring + rationale)."""
    logger.info("Running Porter's Five Forces for %s (%s)", industry, region)
    llm = get_llm(temperature=0.1)
    prompt = (
        f"Conduct a Porter's Five Forces analysis for the '{industry}' industry in '{region}'. "
        "For each force (Competitive Rivalry, Supplier Power, Buyer Power, Threat of Substitution, "
        "Threat of New Entry), assign a score from 1 (Low/Favorable) to 5 (High/Intense) and give a "
        "sharp 2-sentence strategic rationale."
    )
    return llm.invoke(prompt).content


@tool
def gtm_and_pricing_strategy(
    topic: str, location: str = "", stage: str = "New Entrant / Startup Launch"
) -> str:
    """Generate a Go-To-Market blueprint: ICP segments, pricing tiers, channels, roadmap, and risks."""
    logger.info("Generating GTM & pricing strategy for %s (stage=%s)", topic, stage)
    llm = get_llm(temperature=0.2)
    prompt = (
        f"Design an actionable Go-To-Market & Pricing Strategy for: {topic}.\n"
        f"Target Location: {location or 'Global'} | Business Stage: {stage}.\n"
        "Include:\n"
        "1. Ideal Customer Profile (ICP) & Priority Segments\n"
        "2. Value Proposition & Differentiation\n"
        "3. Pricing Model & Monetization Tiers\n"
        "4. Top Customer Acquisition Channels & Unit Economics Drivers\n"
        "5. 3-Phase Execution Roadmap (Phase 1: 0-30d, Phase 2: 31-90d, Phase 3: 3-12m) with KPIs\n"
        "6. Top 4 Execution Risks & Mitigations"
    )
    return llm.invoke(prompt).content
