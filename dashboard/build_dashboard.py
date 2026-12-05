"""Generate a standalone HTML observability & benchmark dashboard from Wolf AI reports and turn logs."""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wolf_ai.config import get_settings  # noqa: E402
from wolf_ai.logging_utils import TurnLogger  # noqa: E402


def _read_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def build_html(reports_dir: Path, log_path: Path) -> str:
    retrieval = _read_json(reports_dir / "retrieval_eval.json")
    router = _read_json(reports_dir / "router_eval.json")
    models = _read_json(reports_dir / "model_comparison.json")
    training = _read_json(reports_dir / "router_training_metrics.json")
    turns = TurnLogger(log_path).read_all()[-25:]

    model_rows = ""
    for row in models.get("results", []):
        model_rows += (
            f"<tr><td>{html.escape(str(row['model']))}</td>"
            f"<td>{html.escape(str(row['persona']))}</td>"
            f"<td>{row['fact_accuracy']:.0%}</td>"
            f"<td>{row['citation_rate']:.0%}</td>"
            f"<td>{row['grounded_rate']:.0%}</td>"
            f"<td>{row['abstention_accuracy']:.0%}</td>"
            f"<td>{row['pii_leak_count']}</td>"
            f"<td>{row['p50_ms']:.1f}</td>"
            f"<td>{row['p95_ms']:.1f}</td>"
            f"<td>${row['est_cost_usd_per_1k_turns']:.4f}</td></tr>"
        )

    ret_rows = ""
    for mode, stats in retrieval.get("ablation", {}).items():
        ret_rows += (
            f"<tr><td>{html.escape(mode)}</td>"
            f"<td>{stats['recall_at_1']:.0%}</td>"
            f"<td>{stats['recall_at_3']:.0%}</td>"
            f"<td>{stats['recall_at_5']:.0%}</td>"
            f"<td>{stats['mrr_at_5']:.3f}</td>"
            f"<td>{stats['p50_ms']:.2f}</td></tr>"
        )

    router_rows = ""
    for _, stats in router.get("baselines", {}).items():
        router_rows += (
            f"<tr><td>{html.escape(str(stats['model']))}</td>"
            f"<td>{stats['accuracy']:.0%}</td>"
            f"<td>{stats['macro_f1']:.3f}</td>"
            f"<td>{stats['p50_ms']:.3f}</td>"
            f"<td>{stats['p95_ms']:.3f}</td></tr>"
        )

    turn_rows = ""
    for t in reversed(turns):
        turn_rows += (
            f"<tr><td>{html.escape(str(t.get('turn_id', '')))}</td>"
            f"<td>{html.escape(str(t.get('redacted_query', ''))[:90])}</td>"
            f"<td>{html.escape(str(t.get('route_intent', '')))}</td>"
            f"<td>{html.escape(str(t.get('abstained', '')))}</td>"
            f"<td>{html.escape(str(t.get('grounded', '')))}</td>"
            f"<td>{t.get('total_ms', 0):.1f}</td>"
            f"<td>{html.escape(str(t.get('error') or 'ok'))}</td></tr>"
        )

    gpu_line = (
        f"Device: {training.get('device_name', 'N/A')} ({training.get('device_used', 'N/A')}) | "
        f"Best Val Acc: {training.get('best_val_acc', 0):.0%} | Train Time: {training.get('train_seconds', 0)}s"
        if training
        else "Training metrics not generated yet."
    )

    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Wolf AI — ML Evaluation & Observability Dashboard</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem auto; max-width: 1120px; background: #0f172a; color: #e2e8f0; line-height: 1.5; }}
    h1, h2 {{ color: #38bdf8; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 1.2rem; margin-bottom: 1.5rem; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.92rem; }}
    th, td {{ padding: 0.55rem 0.7rem; border-bottom: 1px solid #334155; text-align: left; }}
    th {{ color: #94a3b8; font-weight: 600; }}
    code {{ background: #0f172a; padding: 0.15rem 0.35rem; border-radius: 4px; }}
  </style>
</head>
<body>
  <h1>Wolf AI — ML Evaluation &amp; Trace Dashboard</h1>
  <div class="card">
    <h2>GPU Router Training</h2>
    <p>{html.escape(gpu_line)}</p>
  </div>
  <div class="card">
    <h2>1. Model &amp; Prompt Comparison</h2>
    <table><thead><tr><th>Model</th><th>Persona</th><th>Fact Acc</th><th>Citations</th><th>Grounded</th><th>Abstention</th><th>PII Leaks</th><th>p50 ms</th><th>p95 ms</th><th>Cost / 1k</th></tr></thead><tbody>{model_rows}</tbody></table>
  </div>
  <div class="card">
    <h2>2. Hybrid RAG Retrieval Ablation</h2>
    <table><thead><tr><th>Mode</th><th>Recall@1</th><th>Recall@3</th><th>Recall@5</th><th>MRR@5</th><th>p50 ms</th></tr></thead><tbody>{ret_rows}</tbody></table>
  </div>
  <div class="card">
    <h2>3. Tool Router Comparison</h2>
    <table><thead><tr><th>Router</th><th>Accuracy</th><th>Macro-F1</th><th>p50 ms</th><th>p95 ms</th></tr></thead><tbody>{router_rows}</tbody></table>
  </div>
  <div class="card">
    <h2>4. Recent Scrubbed Turn Logs</h2>
    <table><thead><tr><th>Turn ID</th><th>Redacted Query</th><th>Intent</th><th>Abstained</th><th>Grounded</th><th>Total ms</th><th>Status</th></tr></thead><tbody>{turn_rows}</tbody></table>
  </div>
</body>
</html>
"""


def main() -> None:
    settings = get_settings()
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_file = reports_dir / "dashboard.html"
    out_file.write_text(build_html(reports_dir, settings.turn_log_path), encoding="utf-8")
    print(f"Wrote {out_file}")


if __name__ == "__main__":
    main()

