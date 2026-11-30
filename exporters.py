"""Multi-format report exporters (Markdown, HTML, JSON, CSV, PDF)."""

from __future__ import annotations

import html
import io
import re
from typing import Tuple

import pandas as pd
from fpdf import FPDF

from models import ResearchReport


def to_markdown(report: ResearchReport) -> str:
    """Return full Markdown report with header metadata and sources."""
    s = report.structured
    lines = [
        f"# {s.report_title or 'Market Research Intelligence Report'}",
        "",
        f"- **Report ID**: `{report.id}`",
        f"- **Generated (UTC)**: {report.created_at}",
        f"- **Query**: {report.config.query}",
        f"- **Location**: {report.config.location or 'Global'}",
        f"- **Industry**: {report.config.industry}",
        f"- **Depth**: {report.config.depth} | **Model**: {report.telemetry.model}",
        "",
        "---",
        "",
        report.markdown_report.strip(),
        "",
    ]
    if report.citations:
        lines.extend(["---", "", "## Data Sources & Citations", ""])
        for i, c in enumerate(report.citations, start=1):
            badge = "Live Data" if c.is_live_data else "AI Synthesis"
            url_part = f" — [{c.url}]({c.url})" if c.url else ""
            lines.append(f"{i}. **{c.title}** (`{c.provider}` · {badge}){url_part}")
    return "\n".join(lines)


def to_json(report: ResearchReport) -> str:
    """Return formatted JSON export of the full research artifact."""
    return report.model_dump_json(indent=2)


def to_competitors_csv(report: ResearchReport) -> bytes:
    """Export competitor comparison table as CSV bytes."""
    rows = []
    for comp in report.structured.competitors:
        rows.append(
            {
                "Name": comp.name,
                "Category": comp.category,
                "Positioning": comp.positioning,
                "Market Cap ($B)": comp.market_cap_billions,
                "Revenue ($B)": comp.revenue_billions,
                "Profit Margin (%)": comp.profit_margin_pct,
                "Rating (/5)": comp.rating,
                "Reviews Count": comp.reviews_count,
                "Threat Score (1-10)": comp.threat_score,
                "Strengths": "; ".join(comp.key_strengths),
                "Weaknesses": "; ".join(comp.key_weaknesses),
                "Website": comp.website,
                "Data Source": comp.data_source,
            }
        )
    df = pd.DataFrame(rows)
    return df.to_csv(index=False).encode("utf-8")


def to_html_brief(report: ResearchReport) -> str:
    """Generate a clean, self-contained executive HTML brief."""
    s = report.structured
    ms = s.market_sizing
    sent = s.sentiment

    def fmt_b(val):
        return f"${val:,.1f}B" if val is not None else "N/A"

    comp_rows = "".join(
        f"<tr><td>{html.escape(c.name)}</td>"
        f"<td>{html.escape(c.category)}</td>"
        f"<td>{c.threat_score}/10</td>"
        f"<td>{html.escape(c.positioning)}</td>"
        f"<td>{html.escape(c.data_source)}</td></tr>"
        for c in s.competitors
    )

    swot_html = ""
    for label, items, color in [
        ("Strengths", s.swot.strengths, "#10b981"),
        ("Weaknesses", s.swot.weaknesses, "#f59e0b"),
        ("Opportunities", s.swot.opportunities, "#3b82f6"),
        ("Threats", s.swot.threats, "#ef4444"),
    ]:
        li = "".join(f"<li>{html.escape(item)}</li>" for item in items) or "<li>N/A</li>"
        swot_html += (
            f"<div class='swot-box' style='border-top:4px solid {color}'>"
            f"<h4>{label}</h4><ul>{li}</ul></div>"
        )

    recs_html = "".join(f"<li>{html.escape(r)}</li>" for r in s.strategic_recommendations)
    body_html = html.escape(report.markdown_report).replace("\n", "<br>")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>{html.escape(s.report_title)}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; max-width: 1020px; margin: 32px auto; padding: 0 24px; color: #0f172a; line-height: 1.6; }}
  h1 {{ color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 10px; }}
  .meta {{ color: #475569; font-size: 14px; margin-bottom: 24px; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 20px 0; }}
  .kpi {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; }}
  .kpi-label {{ font-size: 12px; color: #64748b; text-transform: uppercase; }}
  .kpi-val {{ font-size: 22px; font-weight: 700; color: #0f172a; }}
  .swot-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin: 20px 0; }}
  .swot-box {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 8px; padding: 14px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 16px 0; }}
  th, td {{ border: 1px solid #e2e8f0; padding: 10px; text-align: left; font-size: 14px; }}
  th {{ background: #f1f5f9; }}
  .report-body {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 20px; margin-top: 20px; }}
</style>
</head>
<body>
  <h1>{html.escape(s.report_title)}</h1>
  <div class="meta">
    Query: <strong>{html.escape(report.config.query)}</strong> |
    Location: {html.escape(report.config.location or 'Global')} |
    Industry: {html.escape(report.config.industry)} |
    Generated: {html.escape(report.created_at)}
  </div>
  <div class="kpis">
    <div class="kpi"><div class="kpi-label">TAM</div><div class="kpi-val">{fmt_b(ms.tam_billions)}</div></div>
    <div class="kpi"><div class="kpi-label">SAM</div><div class="kpi-val">{fmt_b(ms.sam_billions)}</div></div>
    <div class="kpi"><div class="kpi-label">CAGR</div><div class="kpi-val">{f'{ms.cagr_pct:.1f}%' if ms.cagr_pct is not None else 'N/A'}</div></div>
    <div class="kpi"><div class="kpi-label">Positive Sentiment</div><div class="kpi-val">{sent.positive_pct:.0f}%</div></div>
  </div>
  <h2>Executive Summary</h2>
  <p>{html.escape(s.executive_summary)}</p>
  <h2>Strategic Recommendations</h2>
  <ul>{recs_html}</ul>
  <h2>SWOT Matrix</h2>
  <div class="swot-grid">{swot_html}</div>
  <h2>Competitor Matrix</h2>
  <table>
    <thead><tr><th>Competitor</th><th>Category</th><th>Threat</th><th>Positioning</th><th>Source</th></tr></thead>
    <tbody>{comp_rows}</tbody>
  </table>
  <h2>Full Research Narrative</h2>
  <div class="report-body">{body_html}</div>
</body>
</html>"""


def _safe_latin1(text: str) -> str:
    """Normalize common Unicode punctuation to latin-1 safe text for built-in PDF fonts."""
    replacements = {
        "\u2014": "--",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u2192": "->",
        "\u2248": "~",
        "\u20b9": "INR ",
        "\u20ac": "EUR ",
        "\u00a3": "GBP ",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


def to_pdf_bytes(report: ResearchReport) -> bytes:
    """Render an executive PDF document using FPDF2."""
    pdf = FPDF()
    pdf.set_margins(15, 15, 15)
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    def _write_block(height: float, text: str) -> None:
        pdf.set_x(pdf.l_margin)
        safe = _safe_latin1(text)
        try:
            pdf.multi_cell(pdf.epw, height, safe, new_x="LMARGIN", new_y="NEXT")
        except Exception:
            pdf.set_x(pdf.l_margin)
            pdf.multi_cell(
                pdf.epw, height, safe, wrapmode="CHAR", new_x="LMARGIN", new_y="NEXT"
            )

    s = report.structured
    pdf.set_font("Helvetica", "B", 18)
    _write_block(9, s.report_title or "Market Research Report")
    pdf.ln(2)

    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(90, 100, 115)
    meta_line = (
        f"Query: {report.config.query} | Location: {report.config.location or 'Global'} | "
        f"Industry: {report.config.industry} | Model: {report.telemetry.model}"
    )
    _write_block(5, meta_line)
    pdf.ln(4)

    pdf.set_text_color(20, 25, 35)
    cleaned_md = re.sub(r"[`*_]", "", to_markdown(report))
    for line in cleaned_md.splitlines():
        stripped = line.strip()
        if not stripped:
            pdf.ln(3)
            continue
        if stripped.startswith("# "):
            pdf.set_font("Helvetica", "B", 14)
            _write_block(7, stripped[2:])
        elif stripped.startswith("## "):
            pdf.set_font("Helvetica", "B", 12)
            _write_block(6, stripped[3:])
        elif stripped.startswith("### "):
            pdf.set_font("Helvetica", "B", 11)
            _write_block(6, stripped[4:])
        else:
            pdf.set_font("Helvetica", "", 10)
            _write_block(5, stripped)

    raw = pdf.output()
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw)
    return raw.encode("latin-1")

