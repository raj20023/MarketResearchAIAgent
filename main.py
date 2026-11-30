"""CLI entrypoint for Market Research Intelligence Platform."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys

from config import DEPTH_OPTIONS, SUPPORTED_MODELS, get_settings
from exporters import to_html_brief, to_json, to_markdown, to_pdf_bytes
from models import ResearchConfig
from supervisor import Supervisor
from tools.context import get_repository

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def run_cli(argv: list[str] | None = None) -> int:
    """Run market research from the command line or enter interactive mode."""
    settings = get_settings()
    parser = argparse.ArgumentParser(description="Market Research Intelligence CLI")
    parser.add_argument("--query", type=str, help="Market research query")
    parser.add_argument("--location", type=str, default="", help="Target city, country, or region")
    parser.add_argument("--industry", type=str, default="Auto-Detect / General", help="Industry vertical")
    parser.add_argument("--depth", type=str, default="Standard", choices=DEPTH_OPTIONS, help="Analysis depth")
    parser.add_argument("--model", type=str, default=settings.default_model, choices=SUPPORTED_MODELS, help="OpenAI model")
    parser.add_argument("--out", type=str, default="", help="Optional output path (.md, .html, .json, .pdf)")
    args = parser.parse_args(argv)

    if not settings.has_openai:
        print("Error: OPENAI_API_KEY is not set in environment or .env", file=sys.stderr)
        return 1

    supervisor = Supervisor(model=args.model)
    repo = get_repository()

    def _execute(query_text: str) -> None:
        cfg = ResearchConfig(
            query=query_text,
            location=args.location,
            industry=args.industry,
            depth=args.depth,
            model=args.model,
        )
        report = supervisor.run_research(
            cfg,
            progress_callback=lambda ag, st, msg: print(f"[{ag}] ({st}) {msg}"),
        )
        repo.save_report(report)
        print("\n" + "=" * 70)
        print(to_markdown(report))
        print("=" * 70)
        print(
            f"Saved report ID={report.id} | Duration={report.telemetry.duration_seconds}s | "
            f"Tokens={report.telemetry.total_tokens} | Est Cost=${report.telemetry.estimated_cost_usd:.4f}"
        )

        if args.out:
            out_path = Path(args.out)
            ext = out_path.suffix.lower()
            if ext == ".html":
                out_path.write_text(to_html_brief(report), encoding="utf-8")
            elif ext == ".json":
                out_path.write_text(to_json(report), encoding="utf-8")
            elif ext == ".pdf":
                out_path.write_bytes(to_pdf_bytes(report))
            else:
                out_path.write_text(to_markdown(report), encoding="utf-8")
            print(f"Exported report to {out_path}")

    if args.query:
        _execute(args.query)
        return 0

    print("Market Research Intelligence CLI (type 'exit' to quit)")
    print("-" * 55)
    while True:
        try:
            q = input("\nWhat would you like to research? ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not q or q.lower() in {"exit", "quit"}:
            break
        try:
            _execute(q)
        except Exception as exc:
            logger.error("Query failed: %s", exc)
            print(f"Error: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
