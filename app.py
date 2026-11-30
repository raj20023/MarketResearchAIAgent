"""Production Streamlit Executive Dashboard for Market Research AI."""

from __future__ import annotations

import html
import os
from typing import Dict, List

import pandas as pd
import streamlit as st

from config import (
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
from ui.charts import (
    plot_competitor_benchmark,
    plot_market_growth_forecast,
    plot_porters_radar,
    plot_regional_share_donut,
    plot_sentiment_donut,
    plot_tam_sam_som_funnel,
)
from ui.styles import inject_custom_css

st.set_page_config(
    page_title="Market Research Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_custom_css()

TEMPLATES: List[Dict[str, str]] = [
    {
        "label": "☕ Local Business Launch",
        "query": "I want to launch a specialty coffee shop and remote-work cafe in Austin, TX. Estimate local market size, key competitors, customer sentiment, and a launch strategy.",
        "location": "Austin, TX",
        "industry": "Food & Beverage",
        "stage": "New Entrant / Startup Launch",
    },
    {
        "label": "💻 SaaS Competitive Teardown",
        "query": "Compare Netflix, Disney+, and Warner Bros. Discovery in global video streaming: financials, subscriber trends, consumer sentiment, and strategic positioning.",
        "location": "Global",
        "industry": "Media & Entertainment",
        "stage": "Enterprise Strategy & M&A",
    },
    {
        "label": "⚡ EV Market Sizing",
        "query": "Analyze the electric vehicle (EV) market size in Europe with 5-year CAGR projections, regulatory tailwinds, and top OEM competition.",
        "location": "Europe",
        "industry": "Mobility & Transportation",
        "stage": "Investor / Due Diligence",
    },
    {
        "label": "🤖 AI Healthcare Entry",
        "query": "Evaluate market opportunity for an AI clinical documentation assistant for outpatient clinics in the United States.",
        "location": "United States",
        "industry": "Healthcare & Biotech",
        "stage": "New Entrant / Startup Launch",
    },
]


def _init_session_state() -> None:
    defaults = {
        "active_report": None,
        "draft_query": "",
        "draft_location": "",
        "draft_industry": "Auto-Detect / General",
        "draft_stage": "General Market Research",
        "last_run_banner": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


_init_session_state()
repo = get_repository()
settings = get_settings()


# ======================== SIDEBAR ========================
with st.sidebar:
    st.markdown("## 📊 Market Research AI")
    st.caption("Multi-Agent Intelligence Platform v2.0")

    with st.expander("🔑 API & Provider Health", expanded=not settings.has_openai):
        st.markdown(
            f"- OpenAI: {'✅ Connected' if settings.has_openai else '❌ Missing'}\n"
            f"- SerpAPI (Web/News): {'✅ Connected' if settings.has_serp_api else '⚠️ Optional (RSS/DDG fallback)'}\n"
            f"- NewsAPI: {'✅ Connected' if settings.has_news_api else '⚠️ Optional'}\n"
            f"- Google Maps Places: {'✅ Connected' if settings.has_google_maps else '⚠️ Optional'}"
        )
        if not settings.has_openai:
            new_key = st.text_input("OpenAI API Key", type="password", placeholder="sk-...")
            if st.button("Save OpenAI Key", width="stretch") and new_key.strip():
                os.environ["OPENAI_API_KEY"] = new_key.strip()
                st.rerun()

    st.markdown("### ⚙️ Research Configuration")
    model_choice = st.selectbox(
        "LLM Model",
        SUPPORTED_MODELS,
        index=SUPPORTED_MODELS.index(settings.default_model)
        if settings.default_model in SUPPORTED_MODELS
        else 0,
    )
    research_depth = st.select_slider(
        "Analysis Depth", options=DEPTH_OPTIONS, value="Standard"
    )

    st.markdown("### 🤖 Active Specialist Agents")
    use_competitive = st.checkbox("Competitive & SWOT", value=True)
    use_trends = st.checkbox("Market Trends & News", value=True)
    use_consumer = st.checkbox("Consumer Sentiment", value=True)
    use_market_size = st.checkbox("Market Sizing (TAM/SAM)", value=True)
    use_strategy_gtm = st.checkbox("Strategy, 5 Forces & GTM", value=True)

    st.markdown("### 🎯 Target Context")
    location = st.text_input(
        "Target Location / Region",
        key="draft_location",
        placeholder="e.g., San Francisco, Europe, India",
    )
    industry = st.selectbox("Industry Vertical", INDUSTRIES, key="draft_industry")
    business_stage = st.selectbox("Business Perspective", BUSINESS_STAGES, key="draft_stage")
    currency = st.selectbox("Reporting Currency", CURRENCIES, index=0)

    st.markdown("---")
    st.markdown("### 🗂️ Saved Research History")
    history_search = st.text_input(
        "Filter saved reports", placeholder="Search title or industry...", label_visibility="collapsed"
    )
    saved_rows = repo.list_reports(search=history_search, limit=25)
    if not saved_rows:
        st.caption("No saved reports yet. Run your first analysis!")
    else:
        for row in saved_rows:
            star_icon = "⭐" if row["starred"] else "📄"
            label = f"{star_icon} {row['title'][:34]}"
            c1, c2, c3 = st.columns([6, 1.5, 1.5])
            with c1:
                if st.button(label, key=f"load_{row['id']}", width="stretch"):
                    loaded = repo.get_report(row["id"])
                    if loaded:
                        st.session_state.active_report = loaded
                        st.session_state.last_run_banner = ""
                        st.rerun()
            with c2:
                if st.button("★" if row["starred"] else "☆", key=f"star_{row['id']}"):
                    repo.toggle_star(row["id"])
                    st.rerun()
            with c3:
                if st.button("🗑", key=f"del_{row['id']}"):
                    repo.delete_report(row["id"])
                    if (
                        st.session_state.active_report
                        and st.session_state.active_report.id == row["id"]
                    ):
                        st.session_state.active_report = None
                    st.rerun()


# ======================== HEADER & QUERY INPUT ========================
st.markdown(
    """
    <div class="hero-banner">
      <h1>📊 Market Research Intelligence Platform</h1>
      <p>Real-time multi-agent market sizing, live competitor financials, consumer sentiment, Porter's Five Forces & Go-To-Market strategy.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if not settings.has_openai:
    st.warning(
        "Please configure `OPENAI_API_KEY` in `.env` or the sidebar **API & Provider Health** panel to run live research."
    )

if st.session_state.get("last_run_banner"):
    st.success(st.session_state.last_run_banner)
    st.session_state.last_run_banner = ""

st.caption("Quick-start templates:")
tpl_cols = st.columns(len(TEMPLATES))
for idx, tpl in enumerate(TEMPLATES):
    with tpl_cols[idx]:
        if st.button(tpl["label"], width="stretch", key=f"tpl_{idx}"):
            st.session_state.draft_query = tpl["query"]
            st.session_state.draft_location = tpl["location"]
            st.session_state.draft_industry = tpl["industry"]
            st.session_state.draft_stage = tpl["stage"]
            st.rerun()

user_query = st.text_area(
    "Research Objective",
    key="draft_query",
    height=105,
    placeholder="E.g., Analyze the specialty coffee market in Seattle, key competitors, consumer sentiment, and a 90-day launch plan...",
)

any_agent_selected = any(
    [use_competitive, use_trends, use_consumer, use_market_size, use_strategy_gtm]
)

btn_col1, btn_col2, _ = st.columns([2, 1, 5])
with btn_col1:
    run_clicked = st.button(
        "🔍 Conduct Research",
        type="primary",
        disabled=(not user_query.strip()) or (not settings.has_openai) or (not any_agent_selected),
        width="stretch",
    )
with btn_col2:
    if st.button("Clear View", width="stretch"):
        st.session_state.active_report = None
        st.session_state.last_run_banner = ""
        st.rerun()

if not any_agent_selected:
    st.error("Enable at least one Specialist Agent in the sidebar.")


# ======================== EXECUTION ========================
if run_clicked:
    cfg = ResearchConfig(
        query=user_query.strip(),
        location=location.strip(),
        industry=industry,
        depth=research_depth,
        model=model_choice,
        business_stage=business_stage,
        currency=currency,
        use_competitive=use_competitive,
        use_trends=use_trends,
        use_consumer=use_consumer,
        use_market_size=use_market_size,
        use_strategy_gtm=use_strategy_gtm,
    )

    supervisor = Supervisor(model=model_choice)
    with st.status("Orchestrating specialist research agents...", expanded=True) as status_box:
        log_placeholder = st.empty()
        live_logs: List[str] = []

        def on_progress(agent_name: str, state: str, detail: str) -> None:
            icon = "✅" if state == "completed" else "⚙️" if state in ("running", "synthesizing") else "🧭"
            clean_name = agent_name.replace("_", " ").title()
            live_logs.append(f"{icon} **{clean_name}** ({state}) — {detail}")
            log_placeholder.markdown("\n\n".join(live_logs[-10:]))

        try:
            report = supervisor.run_research(cfg, progress_callback=on_progress)
            repo.save_report(report)
            st.session_state.active_report = report
            st.session_state.last_run_banner = (
                f"Research complete in {report.telemetry.duration_seconds}s · "
                f"Tokens: {report.telemetry.total_tokens:,} · "
                f"Est. Cost: ${report.telemetry.estimated_cost_usd:.4f} · Saved to history (`{report.id}`)."
            )
            status_box.update(label="Research completed!", state="complete", expanded=False)
            st.rerun()
        except Exception as exc:
            status_box.update(label=f"Research failed: {exc}", state="error")
            st.exception(exc)


# ======================== REPORT DASHBOARD ========================
def _kpi_card(label: str, value: str, sub: str = "") -> str:
    return (
        f"<div class='kpi-card'>"
        f"<div class='kpi-label'>{html.escape(label)}</div>"
        f"<div class='kpi-value'>{html.escape(value)}</div>"
        f"<div class='kpi-sub'>{html.escape(sub)}</div>"
        f"</div>"
    )


report: ResearchReport | None = st.session_state.get("active_report")

if report is not None:
    s = report.structured
    ms = s.market_sizing
    sent = s.sentiment
    tel = report.telemetry

    st.markdown(f"## {s.report_title}")
    st.caption(
        f"Report ID: `{report.id}` · Model: `{tel.model}` · Duration: `{tel.duration_seconds}s` · "
        f"Providers: `{', '.join(tel.data_providers_used) or 'AI Synthesis'}`"
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        tam_str = f"${ms.tam_billions:,.1f}B" if ms.tam_billions is not None else "N/A"
        st.markdown(_kpi_card("TAM", tam_str, "Total Addressable Market"), unsafe_allow_html=True)
    with k2:
        sam_str = f"${ms.sam_billions:,.1f}B" if ms.sam_billions is not None else "N/A"
        st.markdown(_kpi_card("SAM", sam_str, "Serviceable Market"), unsafe_allow_html=True)
    with k3:
        cagr_str = f"{ms.cagr_pct:.1f}%" if ms.cagr_pct is not None else "N/A"
        st.markdown(_kpi_card("Projected CAGR", cagr_str, "Annual Growth Rate"), unsafe_allow_html=True)
    with k4:
        sent_str = (
            f"{sent.positive_pct:.0f}%"
            if (sent.positive_pct + sent.neutral_pct + sent.negative_pct) > 0
            else "N/A"
        )
        st.markdown(
            _kpi_card("Positive Sentiment", sent_str, f"Sample: {sent.sample_size or 'Synth'}"),
            unsafe_allow_html=True,
        )
    with k5:
        avg_threat = (
            f"{sum(c.threat_score for c in s.competitors) / len(s.competitors):.1f}/10"
            if s.competitors
            else "N/A"
        )
        st.markdown(
            _kpi_card("Avg Threat", avg_threat, f"{len(s.competitors)} Competitors Tracked"),
            unsafe_allow_html=True,
        )

    st.markdown("")

    tabs = st.tabs(
        [
            "📋 Overview",
            "📈 Market Sizing",
            "⚔️ Competitive & SWOT",
            "💬 Consumer & Trends",
            "🚀 Go-To-Market",
            "📄 Full Report & Export",
            "🔎 Sources & Telemetry",
            "🧠 Follow-Up Analyst",
        ]
    )

    with tabs[0]:
        st.subheader("Executive Summary")
        st.write(s.executive_summary or report.markdown_report[:1000])

        c_left, c_right = st.columns(2)
        with c_left:
            st.subheader("Key Takeaways")
            if s.key_takeaways:
                for item in s.key_takeaways:
                    st.markdown(f"- {item}")
            else:
                st.info("See the Full Report tab for detailed narrative findings.")
        with c_right:
            st.subheader("Strategic Recommendations")
            if s.strategic_recommendations:
                for idx, rec in enumerate(s.strategic_recommendations, 1):
                    st.markdown(f"**{idx}.** {rec}")
            else:
                st.info("Enable Strategy & GTM agent for structured action items.")

    with tabs[1]:
        c1, c2 = st.columns(2)
        with c1:
            funnel_fig = plot_tam_sam_som_funnel(ms)
            if funnel_fig:
                st.plotly_chart(funnel_fig, width="stretch")
            else:
                st.info("TAM/SAM/SOM funnel metrics were not populated for this query.")
        with c2:
            growth_fig = plot_market_growth_forecast(ms)
            if growth_fig:
                st.plotly_chart(growth_fig, width="stretch")
            else:
                st.info("5-year forecast trajectory was not populated for this query.")

        c3, c4 = st.columns(2)
        with c3:
            reg_fig = plot_regional_share_donut(ms)
            if reg_fig:
                st.plotly_chart(reg_fig, width="stretch")
        with c4:
            st.subheader("Growth Drivers & Challenges")
            if ms.key_drivers:
                st.markdown("**Key Drivers**")
                for d in ms.key_drivers:
                    st.markdown(f"- 📈 {d}")
            if ms.major_challenges:
                st.markdown("**Major Challenges**")
                for ch in ms.major_challenges:
                    st.markdown(f"- ⚠️ {ch}")
            if ms.methodology_notes:
                st.caption(f"Methodology: {ms.methodology_notes}")

    with tabs[2]:
        comp_fig = plot_competitor_benchmark(s.competitors)
        if comp_fig:
            st.plotly_chart(comp_fig, width="stretch")

        if s.competitors:
            st.subheader("Competitor Intelligence Matrix")
            comp_df = pd.DataFrame(
                [
                    {
                        "Competitor": c.name,
                        "Category": c.category,
                        "Threat (/10)": c.threat_score,
                        "Market Cap ($B)": c.market_cap_billions,
                        "Revenue ($B)": c.revenue_billions,
                        "Rating (/5)": c.rating,
                        "Positioning": c.positioning,
                        "Data Source": c.data_source,
                    }
                    for c in s.competitors
                ]
            )
            st.dataframe(comp_df, width="stretch", hide_index=True)

        st.subheader("SWOT Matrix")
        sw1, sw2 = st.columns(2)
        with sw1:
            items_s = "".join(f"<li>{html.escape(x)}</li>" for x in s.swot.strengths) or "<li>N/A</li>"
            st.markdown(
                f"<div class='swot-card swot-s'><h4>💪 Strengths</h4><ul>{items_s}</ul></div>",
                unsafe_allow_html=True,
            )
            items_o = "".join(f"<li>{html.escape(x)}</li>" for x in s.swot.opportunities) or "<li>N/A</li>"
            st.markdown(
                f"<div class='swot-card swot-o'><h4>🚀 Opportunities</h4><ul>{items_o}</ul></div>",
                unsafe_allow_html=True,
            )
        with sw2:
            items_w = "".join(f"<li>{html.escape(x)}</li>" for x in s.swot.weaknesses) or "<li>N/A</li>"
            st.markdown(
                f"<div class='swot-card swot-w'><h4>⚡ Weaknesses</h4><ul>{items_w}</ul></div>",
                unsafe_allow_html=True,
            )
            items_t = "".join(f"<li>{html.escape(x)}</li>" for x in s.swot.threats) or "<li>N/A</li>"
            st.markdown(
                f"<div class='swot-card swot-t'><h4>🛡️ Threats</h4><ul>{items_t}</ul></div>",
                unsafe_allow_html=True,
            )

        st.subheader("Porter's Five Forces")
        pf_col1, pf_col2 = st.columns([1.1, 1])
        with pf_col1:
            st.plotly_chart(plot_porters_radar(s.porters_five_forces), width="stretch")
        with pf_col2:
            forces = s.porters_five_forces
            for title, fobj in [
                ("Competitive Rivalry", forces.competitive_rivalry),
                ("Supplier Power", forces.supplier_power),
                ("Buyer Power", forces.buyer_power),
                ("Threat of Substitution", forces.threat_of_substitution),
                ("Threat of New Entry", forces.threat_of_new_entry),
            ]:
                st.markdown(f"**{title} ({fobj.score}/5)**: {fobj.rationale or 'N/A'}")

    with tabs[3]:
        sc1, sc2 = st.columns([1, 1.3])
        with sc1:
            sent_fig = plot_sentiment_donut(sent)
            if sent_fig:
                st.plotly_chart(sent_fig, width="stretch")
            else:
                st.info("No sentiment distribution extracted.")
        with sc2:
            st.subheader("Voice of Customer Themes")
            t1, t2 = st.columns(2)
            with t1:
                st.markdown("**Positive Drivers**")
                for p in sent.positive_themes:
                    st.markdown(f"- ✅ {p}")
            with t2:
                st.markdown("**Pain Points & Friction**")
                for n in sent.negative_themes:
                    st.markdown(f"- ❌ {n}")
            if sent.buyer_personas:
                st.markdown("**Key Buyer Personas:** " + " · ".join(sent.buyer_personas))

        if sent.sample_positive_quotes or sent.sample_negative_quotes:
            q1, q2 = st.columns(2)
            with q1:
                for q in sent.sample_positive_quotes[:3]:
                    st.success(f'"{q}"')
            with q2:
                for q in sent.sample_negative_quotes[:3]:
                    st.warning(f'"{q}"')

        st.subheader("Emerging Market Trends")
        if s.trends:
            for tr in s.trends:
                st.markdown(
                    f"<div class='trend-card'><strong>{html.escape(tr.title)}</strong> "
                    f"· <code>Impact: {html.escape(tr.impact_level)}</code> · "
                    f"<code>{html.escape(tr.timeframe)}</code>"
                    f"<br/><span style='opacity:0.88'>{html.escape(tr.description)}</span></div>",
                    unsafe_allow_html=True,
                )
        else:
            st.info("No structured trends extracted for this run.")

    with tabs[4]:
        gtm = s.gtm_strategy
        g1, g2 = st.columns(2)
        with g1:
            st.subheader("Positioning & Monetization")
            st.markdown(f"**Value Proposition:** {gtm.value_proposition or 'N/A'}")
            st.markdown(f"**Pricing Strategy:** {gtm.pricing_model or 'N/A'}")
            if gtm.target_segments:
                st.markdown("**Target Segments (ICP):**")
                for seg in gtm.target_segments:
                    st.markdown(f"- 🎯 {seg}")
        with g2:
            st.subheader("Acquisition Channels")
            if gtm.acquisition_channels:
                for ch in gtm.acquisition_channels:
                    st.markdown(f"- 📣 {ch}")
            else:
                st.info("No channels populated.")

        if gtm.roadmap:
            st.subheader("Phased Execution Roadmap")
            rcols = st.columns(len(gtm.roadmap))
            for idx, phase in enumerate(gtm.roadmap):
                with rcols[idx]:
                    st.markdown(f"#### {phase.phase}")
                    st.caption(phase.timeline)
                    for obj in phase.objectives:
                        st.markdown(f"- {obj}")
                    if phase.kpis:
                        st.markdown("**KPIs:** " + ", ".join(phase.kpis))

        if gtm.risks:
            st.subheader("Risk & Mitigation Matrix")
            risk_df = pd.DataFrame(
                [
                    {"Risk": r.risk, "Severity": r.severity, "Mitigation": r.mitigation}
                    for r in gtm.risks
                ]
            )
            st.dataframe(risk_df, width="stretch", hide_index=True)

    with tabs[5]:
        st.subheader("Export Center")
        ex1, ex2, ex3, ex4, ex5 = st.columns(5)
        with ex1:
            st.download_button(
                "📥 Markdown (.md)",
                data=to_markdown(report),
                file_name=f"market_research_{report.id}.md",
                mime="text/markdown",
                width="stretch",
            )
        with ex2:
            st.download_button(
                "🌐 HTML Brief (.html)",
                data=to_html_brief(report),
                file_name=f"market_research_{report.id}.html",
                mime="text/html",
                width="stretch",
            )
        with ex3:
            st.download_button(
                "📕 Executive PDF (.pdf)",
                data=to_pdf_bytes(report),
                file_name=f"market_research_{report.id}.pdf",
                mime="application/pdf",
                width="stretch",
            )
        with ex4:
            st.download_button(
                "📊 Competitors (.csv)",
                data=to_competitors_csv(report),
                file_name=f"competitors_{report.id}.csv",
                mime="text/csv",
                width="stretch",
            )
        with ex5:
            st.download_button(
                "🧾 Raw JSON (.json)",
                data=to_json(report),
                file_name=f"market_research_{report.id}.json",
                mime="application/json",
                width="stretch",
            )

        st.markdown("---")
        st.markdown(report.markdown_report)

    with tabs[6]:
        t_col1, t_col2, t_col3, t_col4 = st.columns(4)
        t_col1.metric("Total Tokens", f"{tel.total_tokens:,}")
        t_col2.metric("Prompt / Completion", f"{tel.prompt_tokens:,} / {tel.completion_tokens:,}")
        t_col3.metric("Estimated Cost", f"${tel.estimated_cost_usd:.4f}")
        t_col4.metric("Execution Time", f"{tel.duration_seconds}s")

        st.subheader("Data Sources & Provenance")
        if report.citations:
            for c in report.citations:
                badge = (
                    "<span class='badge-live'>LIVE API</span>"
                    if c.is_live_data
                    else "<span class='badge-ai'>AI SYNTHESIS</span>"
                )
                safe_title = html.escape(c.title)
                safe_provider = html.escape(c.provider)
                if c.url:
                    safe_url = html.escape(c.url, quote=True)
                    link_html = f" — <a href='{safe_url}' target='_blank' rel='noopener noreferrer'>{safe_url}</a>"
                else:
                    link_html = ""
                st.markdown(
                    f"{badge} <strong>{safe_title}</strong> (<code>{safe_provider}</code>){link_html}",
                    unsafe_allow_html=True,
                )
                if c.snippet:
                    st.caption(c.snippet)
        else:
            st.info("No external citations recorded for this run.")

        st.subheader("Agent Execution Trace")
        for step in tel.steps:
            st.markdown(f"- `{step.agent_name}` · **{step.status}** — {step.summary}")

    with tabs[7]:
        st.subheader("Interactive Follow-Up Analyst")
        st.caption("Ask deep-dive questions grounded in this report (automatically saved to history).")

        for msg in report.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        followup_q = st.chat_input("Ask a follow-up question about this market research...")
        if followup_q:
            report.chat_history.append({"role": "user", "content": followup_q})
            with st.spinner("Analyzing report context..."):
                sup = Supervisor(model=report.config.model)
                answer = sup.answer_followup(report, followup_q)
            report.chat_history.append({"role": "assistant", "content": answer})
            repo.save_report(report)
            st.session_state.active_report = report
            st.rerun()

# ======================== SIDE-BY-SIDE COMPARE MODE ========================
if len(saved_rows) >= 2:
    with st.expander("⚖️ Compare Two Saved Reports"):
        options = {f"{r['title'][:45]} ({r['id']})": r["id"] for r in saved_rows}
        labels = list(options.keys())
        ca, cb = st.columns(2)
        with ca:
            sel_a = st.selectbox("Report A", labels, index=0, key="cmp_a")
        with cb:
            sel_b = st.selectbox("Report B", labels, index=1, key="cmp_b")
        if sel_a == sel_b:
            st.info("Select two different reports to compare metrics side-by-side.")
        elif sel_a and sel_b:
            rep_a = repo.get_report(options[sel_a])
            rep_b = repo.get_report(options[sel_b])
            if rep_a and rep_b:
                cmp_df = pd.DataFrame(
                    [
                        {
                            "Metric": "TAM ($B)",
                            "Report A": rep_a.structured.market_sizing.tam_billions,
                            "Report B": rep_b.structured.market_sizing.tam_billions,
                        },
                        {
                            "Metric": "SAM ($B)",
                            "Report A": rep_a.structured.market_sizing.sam_billions,
                            "Report B": rep_b.structured.market_sizing.sam_billions,
                        },
                        {
                            "Metric": "CAGR (%)",
                            "Report A": rep_a.structured.market_sizing.cagr_pct,
                            "Report B": rep_b.structured.market_sizing.cagr_pct,
                        },
                        {
                            "Metric": "Positive Sentiment (%)",
                            "Report A": rep_a.structured.sentiment.positive_pct,
                            "Report B": rep_b.structured.sentiment.positive_pct,
                        },
                        {
                            "Metric": "Competitors Tracked",
                            "Report A": len(rep_a.structured.competitors),
                            "Report B": len(rep_b.structured.competitors),
                        },
                    ]
                )
                st.dataframe(cmp_df, width="stretch", hide_index=True)

st.markdown("---")
st.markdown(
    "<div style='text-align:center; opacity:0.7; font-size:0.85rem;'>"
    "Market Research Intelligence v2.0 · Multi-Agent LangGraph Platform"
    "</div>",
    unsafe_allow_html=True,
)
