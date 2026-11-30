"""Multi-agent LangGraph supervisor with streaming telemetry, structured extraction, and follow-up Q&A."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import logging
import time
from typing import Any, Callable, Dict, List, Optional, Union
import warnings

from langchain_core.callbacks import UsageMetadataCallbackHandler
from langgraph_supervisor import create_supervisor

from agent_definitions import build_agents
from config import estimate_cost_usd, get_settings
from models import (
    AgentExecutionStep,
    ExecutionTelemetry,
    ResearchConfig,
    ResearchReport,
    StructuredResearchPayload,
)
from tools.context import (
    get_collected_citations,
    get_collected_providers,
    get_llm,
    start_citation_scope,
)

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, str, str], None]

AGENT_DESCRIPTIONS: Dict[str, str] = {
    "competitive_analysis_agent": "Analyzes competitors, public financials, positioning, and SWOT.",
    "market_trends_agent": "Identifies emerging industry trends, news signals, and regulatory shifts.",
    "consumer_insights_agent": "Gathers consumer sentiment, customer pain points, and buyer personas.",
    "market_sizing_agent": "Estimates TAM/SAM/SOM, CAGR, 5-year forecasts, and regional shares.",
    "strategy_gtm_agent": "Evaluates Porter's Five Forces, pricing strategy, GTM roadmap, and risks.",
}


@dataclass
class Message:
    role: str
    content: str


class Supervisor:
    """Configurable multi-agent market research orchestrator."""

    def __init__(self, model: Optional[str] = None) -> None:
        settings = get_settings()
        self.default_model = model or settings.default_model

    def _build_supervisor_graph(self, config: ResearchConfig):
        active_names = config.active_agent_names()
        if not active_names:
            active_names = ["market_trends_agent"]
        agents = build_agents(
            active_names=active_names,
            model=config.model,
            depth=config.depth,
        )
        llm = get_llm(model=config.model, temperature=0.2)
        return create_supervisor(
            model=llm,
            agents=agents,
            tools=[],
            prompt=self._create_prompt(config, active_names),
        ).compile()

    def _create_prompt(self, config: ResearchConfig, active_names: List[str]) -> str:
        agent_bullets = "\n".join(
            f"- **{name}**: {AGENT_DESCRIPTIONS.get(name, 'Specialized research agent.')}"
            for name in active_names
        )
        return f"""You are a Chief Market Research Supervisor coordinating a team of specialized AI analysts.
Today's date is: {datetime.today().strftime('%Y-%m-%d')}

Research Context:
- Target Location: {config.location or 'Global'}
- Industry Focus: {config.industry}
- Business Stage: {config.business_stage}
- Analysis Depth: {config.depth}
- Reporting Currency: {config.currency}

Your active team (consult each active specialist listed below in sequence):
{agent_bullets}

After gathering findings from all active specialists, synthesize an executive-grade Markdown report with:
1. **Executive Summary** — Core thesis, headline TAM/CAGR/sentiment numbers, and top takeaways.
2. **Market Sizing & Growth Forecast** — TAM, SAM, SOM, CAGR, 5-year outlook, and regional breakdown.
3. **Competitive Landscape & SWOT** — Key players, comparative benchmarks, and SWOT insights.
4. **Consumer Sentiment & Buyer Insights** — Sentiment split, positive drivers, pain points, and personas.
5. **Emerging Market Trends & Industry Forces** — Key shifts, Porter's Five Forces takeaways, and regulations.
6. **Strategic Recommendations & Go-To-Market Roadmap** — Concrete next steps, pricing/channel strategy, and risk mitigations.

Rules:
- Ground claims in the data returned by your agents; clearly distinguish live metrics from estimates.
- Avoid fluff; use clean tables, bold metrics, and actionable business language."""

    @staticmethod
    def format_prompt_query(config: ResearchConfig) -> str:
        """Build enriched query string preserving user intent and sidebar parameters."""
        parts = [config.query.strip()]
        if config.location.strip() and config.location.lower() not in config.query.lower():
            parts.append(f"Target location: {config.location.strip()}.")
        if (
            config.industry
            and config.industry != "Auto-Detect / General"
            and config.industry.lower() not in config.query.lower()
        ):
            parts.append(f"Industry focus: {config.industry}.")
        if config.business_stage and config.business_stage != "General Market Research":
            parts.append(f"Business stage perspective: {config.business_stage}.")
        parts.append(f"Requested depth: {config.depth}. Currency: {config.currency}.")
        return " ".join(parts)

    def _extract_structured_payload(
        self,
        config: ResearchConfig,
        markdown_report: str,
        raw_agent_notes: List[str],
        usage_cb: UsageMetadataCallbackHandler,
    ) -> StructuredResearchPayload:
        """Use structured output to populate dashboard KPIs, charts, and matrices."""
        try:
            extractor_model = config.model
            # Use fast structured output on the selected model (or gpt-4o-mini fallback if needed)
            llm = get_llm(model=extractor_model, temperature=0.0).with_structured_output(
                StructuredResearchPayload
            )
            context_notes = "\n\n---\n\n".join(raw_agent_notes)[-8000:]
            extraction_prompt = f"""Extract structured market intelligence from the research report below so an interactive dashboard can plot charts and tables accurately.
Do not invent wildly inconsistent numbers; use exact figures from the report where present, and sensible derived values (e.g., 5-year forecast from TAM + CAGR) where needed.

Query: {config.query}
Location: {config.location or 'Global'}
Industry: {config.industry}

FINAL REPORT:
{markdown_report[:14000]}

SUPPORTING AGENT OUTPUTS:
{context_notes}"""
            payload = llm.invoke(
                extraction_prompt, config={"callbacks": [usage_cb]}
            )
            if isinstance(payload, StructuredResearchPayload):
                return payload
            return StructuredResearchPayload.model_validate(payload)
        except Exception as exc:
            logger.warning("Structured extraction fallback triggered: %s", exc)
            return StructuredResearchPayload(
                report_title=f"Market Research: {config.query[:70]}",
                executive_summary=markdown_report[:600],
            )

    def run_research(
        self,
        config: ResearchConfig,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> ResearchReport:
        """Execute full multi-agent research with live streaming callbacks and telemetry."""
        start_time = time.perf_counter()
        start_citation_scope()
        usage_cb = UsageMetadataCallbackHandler()

        steps: List[AgentExecutionStep] = []
        executed_agents: List[str] = []
        raw_agent_notes: List[str] = []
        final_markdown = ""

        def _notify(agent_name: str, status: str, detail: str) -> None:
            steps.append(
                AgentExecutionStep(agent_name=agent_name, status=status, summary=detail[:240])
            )
            if progress_callback:
                try:
                    progress_callback(agent_name, status, detail)
                except Exception:
                    pass

        graph = self._build_supervisor_graph(config)
        enriched_query = self.format_prompt_query(config)
        input_data = {"messages": [{"role": "user", "content": enriched_query}]}

        _notify("supervisor", "started", "Planning specialist delegation...")

        for chunk in graph.stream(
            input_data,
            config={"callbacks": [usage_cb], "recursion_limit": 40},
            stream_mode="updates",
        ):
            for node_name, update in chunk.items():
                if not isinstance(update, dict):
                    continue
                msgs = update.get("messages", [])
                if not msgs:
                    continue
                last_msg = msgs[-1]
                content = getattr(last_msg, "content", "") or ""
                if isinstance(content, list):
                    content = " ".join(str(part) for part in content)

                if node_name == "supervisor":
                    if content.strip():
                        final_markdown = content.strip()
                        _notify("supervisor", "synthesizing", "Updating executive synthesis...")
                    else:
                        _notify("supervisor", "delegating", "Routing task to specialist agent...")
                else:
                    if node_name not in executed_agents:
                        executed_agents.append(node_name)
                    if content.strip():
                        raw_agent_notes.append(f"[{node_name}]\n{content.strip()}")
                    _notify(
                        node_name,
                        "completed",
                        content.strip()[:160] or f"{node_name} finished analysis.",
                    )

        if not final_markdown:
            # Safety fallback if final chunk wasn't captured
            result = graph.invoke(input_data, config={"callbacks": [usage_cb]})
            final_markdown = result["messages"][-1].content

        _notify("extractor", "running", "Building structured metrics & chart payloads...")
        structured = self._extract_structured_payload(
            config, final_markdown, raw_agent_notes, usage_cb
        )
        _notify("extractor", "completed", "Dashboard data ready.")

        duration = round(time.perf_counter() - start_time, 2)

        prompt_tokens = 0
        completion_tokens = 0
        for model_usage in usage_cb.usage_metadata.values():
            prompt_tokens += int(model_usage.get("input_tokens", 0))
            completion_tokens += int(model_usage.get("output_tokens", 0))
        total_tokens = prompt_tokens + completion_tokens
        cost_usd = estimate_cost_usd(config.model, prompt_tokens, completion_tokens)

        telemetry = ExecutionTelemetry(
            model=config.model,
            duration_seconds=duration,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            estimated_cost_usd=cost_usd,
            agents_executed=executed_agents or config.active_agent_names(),
            data_providers_used=get_collected_providers(),
            steps=steps,
        )

        return ResearchReport(
            config=config,
            markdown_report=final_markdown,
            structured=structured,
            citations=get_collected_citations(),
            telemetry=telemetry,
        )

    def answer_followup(self, report: ResearchReport, question: str) -> str:
        """Answer a follow-up analyst question grounded in the generated report."""
        llm = get_llm(model=report.config.model, temperature=0.2)
        recent_chat = "\n".join(
            f"{m['role'].upper()}: {m['content']}" for m in report.chat_history[-6:]
        )
        prompt = f"""You are a senior Market Research Analyst answering a follow-up question about an existing research report.
Base your response on the report context below, and clearly note if a specific detail requires fresh external research.

ORIGINAL QUERY: {report.config.query}
REPORT SUMMARY & BODY:
{report.markdown_report[:12000]}

RECENT Q&A:
{recent_chat}

USER FOLLOW-UP QUESTION:
{question}"""
        return llm.invoke(prompt).content

    def run(self, messages: Optional[Union[str, Message, Dict[str, Any]]] = None) -> str:
        """Backward-compatible synchronous string interface."""
        if messages is None:
            raise ValueError("A research query or Message is required.")
        if isinstance(messages, Message):
            query = messages.content
        elif isinstance(messages, dict):
            query = str(messages.get("content", ""))
        else:
            query = str(messages)

        config = ResearchConfig(query=query, model=self.default_model)
        report = self.run_research(config)
        return report.markdown_report
