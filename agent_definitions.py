"""Specialized LangChain/LangGraph agent definitions for Market Research AI."""

from __future__ import annotations

from datetime import datetime
import logging
from typing import List, Optional

from langchain.agents import create_agent

from tools import (
    analyze_competitors,
    consumer_sentiment_analysis,
    financial_market_benchmark,
    gtm_and_pricing_strategy,
    market_size_estimation,
    porters_five_forces_analysis,
    search_news,
    swot_analysis,
    web_research_search,
)
from tools.context import get_llm

logger = logging.getLogger(__name__)


def _today_str() -> str:
    return datetime.today().strftime("%Y-%m-%d")


def _depth_guidance(depth: str) -> str:
    if depth == "Comprehensive":
        return "Depth: Comprehensive — provide exhaustive metrics, multi-competitor benchmarks, risks, and granular segmentation."
    if depth == "Basic":
        return "Depth: Basic — keep analysis concise with high-signal executive bullet points."
    return "Depth: Standard — provide balanced quantitative metrics and actionable strategic insights."


def create_competitive_analysis_agent(model: Optional[str] = None, depth: str = "Standard"):
    """Create a competitive analysis specialist agent."""
    tools = [
        analyze_competitors,
        financial_market_benchmark,
        swot_analysis,
        web_research_search,
    ]
    prompt = f"""Today's date is: {_today_str()}
You are a senior Competitive Intelligence Specialist. {_depth_guidance(depth)}

Your tools:
- `analyze_competitors(company_name, competitors, location)`: Compares a primary entity/concept against named competitors using live financial, local Maps, or web data.
- `financial_market_benchmark(companies)`: Retrieves live public equity metrics (Market Cap, Revenue, Margin, P/E, 1Y Return) via Yahoo Finance.
- `swot_analysis(company_name, location)`: Builds a company-specific SWOT matrix.
- `web_research_search(query)`: Finds web benchmarks and private competitor facts.

Instructions:
1. Identify 3-6 key direct and indirect competitors relevant to the user's query and location.
2. Run `analyze_competitors` (and `financial_market_benchmark` when public companies are involved).
3. Run `swot_analysis` for the primary company or business concept.
4. Summarize competitive positioning, differentiation gaps, and relative threat levels clearly for the Supervisor."""

    return create_agent(
        model=get_llm(model=model, temperature=0.1),
        tools=tools,
        system_prompt=prompt,
        name="competitive_analysis_agent",
    )


def create_consumer_insights_agent(model: Optional[str] = None, depth: str = "Standard"):
    """Create a consumer behavior and sentiment specialist agent."""
    tools = [
        consumer_sentiment_analysis,
        web_research_search,
    ]
    prompt = f"""Today's date is: {_today_str()}
You are a Consumer Insights & Voice-of-Customer Specialist. {_depth_guidance(depth)}

Your tools:
- `consumer_sentiment_analysis(product, location)`: Analyzes live review sentiment (Positive/Neutral/Negative %), themes, and customer pain points.
- `web_research_search(query)`: Researches buyer demographics, willingness to pay, and adoption barriers.

Instructions:
1. Run `consumer_sentiment_analysis` on the target product/service (passing location if local).
2. Identify key buyer personas, unmet needs, decision criteria, and sentiment drivers.
3. Return structured insights with clear percentages, positive themes, and pain points to the Supervisor."""

    return create_agent(
        model=get_llm(model=model, temperature=0.1),
        tools=tools,
        system_prompt=prompt,
        name="consumer_insights_agent",
    )


def create_market_sizing_agent(model: Optional[str] = None, depth: str = "Standard"):
    """Create a TAM/SAM/SOM market sizing and forecasting specialist agent."""
    tools = [
        market_size_estimation,
        web_research_search,
    ]
    prompt = f"""Today's date is: {_today_str()}
You are a Market Sizing & Quantitative Forecasting Specialist. {_depth_guidance(depth)}

Your tools:
- `market_size_estimation(industry, region, include_local)`: Estimates TAM, CAGR, 5-year projection, and regional market breakdown using live market report signals.
- `web_research_search(query)`: Finds additional industry sizing reports and macroeconomic drivers.

Instructions:
1. Run `market_size_estimation` for the target industry and geography (set `include_local=True` for global/multi-region queries).
2. Provide explicit TAM, SAM, and SOM estimates, CAGR %, a 5-year annual trajectory, and regional shares.
3. State your methodology, key assumptions, and growth catalysts/headwinds clearly."""

    return create_agent(
        model=get_llm(model=model, temperature=0.1),
        tools=tools,
        system_prompt=prompt,
        name="market_sizing_agent",
    )


def create_market_trends_agent(model: Optional[str] = None, depth: str = "Standard"):
    """Create a market trends, news, and regulatory intelligence specialist agent."""
    tools = [
        search_news,
        web_research_search,
    ]
    prompt = f"""Today's date is: {_today_str()}
You are a Market Trends, Innovation & Regulatory Intelligence Specialist. {_depth_guidance(depth)}

Your tools:
- `search_news(query)`: Retrieves recent news articles and extracts emerging market trends.
- `web_research_search(query)`: Researches regulatory shifts, funding activity, and technology adoption.

Instructions:
1. Run `search_news` for the target market, industry, and location.
2. Identify 4-6 concrete emerging trends with impact level (High/Medium/Low), timeframe, and strategic implications.
3. Highlight regulatory, technological, and macroeconomic tailwinds or headwinds for the Supervisor."""

    return create_agent(
        model=get_llm(model=model, temperature=0.1),
        tools=tools,
        system_prompt=prompt,
        name="market_trends_agent",
    )


def create_strategy_gtm_agent(model: Optional[str] = None, depth: str = "Standard"):
    """Create a Porter's Five Forces & Go-To-Market strategy specialist agent."""
    tools = [
        porters_five_forces_analysis,
        gtm_and_pricing_strategy,
    ]
    prompt = f"""Today's date is: {_today_str()}
You are a Corporate Strategy & Go-To-Market (GTM) Architect. {_depth_guidance(depth)}

Your tools:
- `porters_five_forces_analysis(industry, region)`: Evaluates industry attractiveness across all 5 competitive forces (1-5 scale).
- `gtm_and_pricing_strategy(topic, location, stage)`: Builds ICP segments, pricing tiers, acquisition channels, phased execution roadmap, and risk mitigations.

Instructions:
1. Run `porters_five_forces_analysis` for the relevant industry and region.
2. Run `gtm_and_pricing_strategy` tailored to the user's business stage and location.
3. Return actionable monetization, GTM, KPI, and risk-mitigation recommendations to the Supervisor."""

    return create_agent(
        model=get_llm(model=model, temperature=0.15),
        tools=tools,
        system_prompt=prompt,
        name="strategy_gtm_agent",
    )


AGENT_BUILDERS = {
    "competitive_analysis_agent": create_competitive_analysis_agent,
    "market_trends_agent": create_market_trends_agent,
    "consumer_insights_agent": create_consumer_insights_agent,
    "market_sizing_agent": create_market_sizing_agent,
    "strategy_gtm_agent": create_strategy_gtm_agent,
}


def build_agents(
    active_names: Optional[List[str]] = None,
    model: Optional[str] = None,
    depth: str = "Standard",
) -> List:
    """Build only the requested specialist agents lazily."""
    names = active_names or list(AGENT_BUILDERS.keys())
    built = []
    for name in names:
        builder = AGENT_BUILDERS.get(name)
        if builder is not None:
            built.append(builder(model=model, depth=depth))
    if not built:
        built.append(create_market_trends_agent(model=model, depth=depth))
    return built

