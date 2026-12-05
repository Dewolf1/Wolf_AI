"""Offline text CLI for Wolf AI (testing, RAG queries, and turn inspection)."""

from __future__ import annotations

import asyncio
import json

import typer
from eval.analyze_failures import summarize_logs
from rich.console import Console
from rich.markup import escape

from wolf_ai.config import get_settings
from wolf_ai.engine import WolfEngine

app = typer.Typer(help="Wolf AI offline CLI")
console = Console()


@app.command()
def ask(
    query: str = typer.Argument(..., help="User utterance or query"),
    offline: bool = typer.Option(False, "--offline", help="Use extractive offline RAG without Gemini API calls"),
    dry_run_tools: bool = typer.Option(False, "--dry-run-tools", help="Do not launch OS apps/browsers"),
) -> None:
    """Ask Wolf AI a single question via the unified engine."""
    engine = WolfEngine()
    res = asyncio.run(
        engine.handle_query(
            query,
            use_llm=not offline,
            execute_os_tools=not dry_run_tools,
        )
    )
    console.print(f"[bold cyan]Route:[/bold cyan] {res.route_intent} ({res.route_confidence:.2f})")
    if res.citations:
        console.print(f"[bold green]Citations:[/bold green] {escape(' '.join(res.citations))}")
    console.print(f"[bold]Answer:[/bold] {escape(res.answer)}")
    console.print(
        f"[dim]total={res.total_ms:.1f}ms retrieve={res.retrieve_ms:.1f}ms "
        f"rerank={res.rerank_ms:.1f}ms llm={res.llm_ms:.1f}ms cache_hit={res.cache_hit}[/dim]"
    )


@app.command()
def stats() -> None:
    """Summarize turn logs and failure slices."""
    settings = get_settings()
    summary = summarize_logs(settings.turn_log_path)
    console.print_json(json.dumps(summary))


if __name__ == "__main__":
    app()
