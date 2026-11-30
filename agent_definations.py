"""Backward-compatible alias module for agent_definitions."""

from agent_definitions import (
    AGENT_BUILDERS,
    build_agents,
    create_competitive_analysis_agent,
    create_consumer_insights_agent,
    create_market_sizing_agent,
    create_market_trends_agent,
    create_strategy_gtm_agent,
)

__all__ = [
    "AGENT_BUILDERS",
    "build_agents",
    "create_competitive_analysis_agent",
    "create_consumer_insights_agent",
    "create_market_sizing_agent",
    "create_market_trends_agent",
    "create_strategy_gtm_agent",
]
