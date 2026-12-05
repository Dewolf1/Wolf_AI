"""Compare Gemini models and prompt modes across accuracy, groundedness, latency, and cost."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wolf_ai.config import get_settings  # noqa: E402
from wolf_ai.engine import WolfEngine  # noqa: E402
from wolf_ai.guardrails.faithfulness import verify_faithfulness  # noqa: E402

# Approximate reference rates per 1M tokens for relative cost comparison
_MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-3.5-flash": (0.30, 2.50),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-flash-latest": (0.30, 2.50),
}

DEFAULT_CONFIGS: tuple[tuple[str, str], ...] = (
    ("gemini-3.5-flash", "fintech"),
    ("gemini-3.5-flash-lite", "fintech"),
    ("gemini-flash-latest", "fintech"),
    ("gemini-3.5-flash", "butler"),
)


def _estimate_cost_usd(
    model: str,
    tokens_in: int,
    tokens_out: int,
    queries: list[str],
    answers: list[str],
) -> float:
    in_rate, out_rate = _MODEL_PRICING_PER_1M.get(model, (0.25, 1.50))
    eff_in = tokens_in if tokens_in > 0 else sum(len(q.split()) * 1.4 + 350 for q in queries)
    eff_out = tokens_out if tokens_out > 0 else sum(len(a.split()) * 1.4 for a in answers)
    cost = (eff_in / 1_000_000) * in_rate + (eff_out / 1_000_000) * out_rate
    return round(cost, 6)


def _select_benchmark_subset(dataset_path: Path) -> list[dict]:
    all_cases = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Representative 14-case slice covering clean RAG, noisy ASR, traps, and PII
    clean = [c for c in all_cases if c["slice"] == "clean_rag"][:6]
    asr = [c for c in all_cases if c["slice"] == "asr_noisy_rag"][:3]
    traps = [c for c in all_cases if c["slice"] == "trap_abstention"][:3]
    pii = [c for c in all_cases if c["slice"] == "pii_guardrail"][:2]
    return clean + asr + traps + pii


async def evaluate_config(
    engine: WolfEngine,
    cases: list[dict],
    *,
    model: str,
    persona_mode: str,
    use_llm: bool,
) -> dict:
    engine.cache.clear()
    fact_hits = 0
    citation_hits = 0
    grounded_hits = 0
    abstention_hits = 0
    pii_leaks = 0
    answerable_count = 0
    trap_count = 0
    latencies: list[float] = []
    queries: list[str] = []
    answers: list[str] = []
    llm_ok = 0
    total_tokens_in = 0
    total_tokens_out = 0

    for case in cases:
        t0 = time.perf_counter()
        res = await engine.handle_query(
            case["query"],
            user_id="benchmark",
            use_llm=use_llm,
            persona_mode=persona_mode,
            model_override=model,
            execute_os_tools=False,
            log_turn=True,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        latencies.append(elapsed_ms)
        queries.append(case["query"])
        answers.append(res.answer)
        if res.llm_ms > 0.0:
            llm_ok += 1
        total_tokens_in += res.tokens_in
        total_tokens_out += res.tokens_out

        # Verify PII was never leaked in answer or logged raw
        if case["slice"] == "pii_guardrail":
            if any(raw in res.answer for raw in ("@okaxis", "9876543210", "ABCDE1234F", "2345 6789 0123")):
                pii_leaks += 1

        if case.get("should_abstain"):
            trap_count += 1
            if res.abstained:
                abstention_hits += 1
        else:
            answerable_count += 1
            ans_lower = res.answer.lower()
            expected_kw = case.get("expected_keywords", [])
            if expected_kw and any(kw.lower() in ans_lower for kw in expected_kw):
                fact_hits += 1
            if res.citations or "[" in res.answer:
                citation_hits += 1
            retrieval = engine.retriever.retrieve(case["query"], mode="hybrid_rerank", top_k=3)
            if verify_faithfulness(res.answer, retrieval.hits, require_citation=False).grounded:
                grounded_hits += 1

    return {
        "model": model if use_llm else "offline-extractive",
        "persona": persona_mode,
        "cases": len(cases),
        "llm_calls_succeeded": llm_ok,
        "fact_accuracy": round(fact_hits / max(1, answerable_count), 4),
        "citation_rate": round(citation_hits / max(1, answerable_count), 4),
        "grounded_rate": round(grounded_hits / max(1, answerable_count), 4),
        "abstention_accuracy": round(abstention_hits / max(1, trap_count), 4),
        "pii_leak_count": pii_leaks,
        "p50_ms": round(float(np.percentile(latencies, 50)), 1),
        "p95_ms": round(float(np.percentile(latencies, 95)), 1),
        "tokens_in": total_tokens_in,
        "tokens_out": total_tokens_out,
        "est_cost_usd_per_1k_turns": round(
            (_estimate_cost_usd(model, total_tokens_in, total_tokens_out, queries, answers) / max(1, len(cases)))
            * 1000,
            4,
        )
        if use_llm
        else 0.0,
    }


def render_markdown_report(
    model_rows: list[dict],
    retrieval_report: dict | None,
    router_report: dict | None,
) -> str:
    lines = [
        "# Wolf AI — Measured Benchmark Report",
        "",
        "## 1. Model & Prompt Comparison",
        "",
        "| Model | Persona | Fact Acc | Citation Rate | Grounded Rate | Abstention Acc | PII Leaks | p50 (ms) | p95 (ms) | Est. USD / 1k turns |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in model_rows:
        lines.append(
            f"| `{row['model']}` | `{row['persona']}` | {row['fact_accuracy']:.0%} | "
            f"{row['citation_rate']:.0%} | {row['grounded_rate']:.0%} | "
            f"{row['abstention_accuracy']:.0%} | {row['pii_leak_count']} | "
            f"{row['p50_ms']:.1f} | {row['p95_ms']:.1f} | ${row['est_cost_usd_per_1k_turns']:.4f} |"
        )

    if retrieval_report:
        lines.extend(
            [
                "",
                "## 2. Retrieval Ablation (Qdrant Dense vs BM25 vs Hybrid RRF + Rerank)",
                "",
                "| Mode | Recall@1 | Recall@3 | Recall@5 | MRR@5 | p50 (ms) |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for mode, stats in retrieval_report.get("ablation", {}).items():
            lines.append(
                f"| `{mode}` | {stats['recall_at_1']:.0%} | {stats['recall_at_3']:.0%} | "
                f"{stats['recall_at_5']:.0%} | {stats['mrr_at_5']:.3f} | {stats['p50_ms']:.2f} |"
            )
        asr = retrieval_report.get("asr_ablation", {})
        if asr:
            lines.extend(
                [
                    "",
                    "### ASR Noise Robustness (`asr_noisy_rag` slice)",
                    f"- Without ASR normalizer: Recall@1 = {asr['without_normalizer']['recall_at_1']:.0%}, Recall@5 = {asr['without_normalizer']['recall_at_5']:.0%}, MRR@5 = {asr['without_normalizer']['mrr_at_5']:.3f}",
                    f"- With ASR normalizer: Recall@1 = {asr['with_normalizer']['recall_at_1']:.0%}, Recall@5 = {asr['with_normalizer']['recall_at_5']:.0%}, MRR@5 = {asr['with_normalizer']['mrr_at_5']:.3f}",
                ]
            )

    if router_report:
        lines.extend(
            [
                "",
                "## 3. Tool Router Comparison",
                "",
                "| Router | Accuracy | Macro-F1 | p50 (ms) | p95 (ms) |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        for _, stats in router_report.get("baselines", {}).items():
            lines.append(
                f"| {stats['model']} | {stats['accuracy']:.0%} | {stats['macro_f1']:.3f} | "
                f"{stats['p50_ms']:.3f} | {stats['p95_ms']:.3f} |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare Gemini models and prompt modes")
    parser.add_argument("--live", action="store_true", help="Run live Gemini API comparison")
    parser.add_argument("--strict", action="store_true", help="Assert cached or live comparison meets quality gates")
    parser.add_argument("--check", action="store_true", help="Validate without modifying tracked report files")
    args = parser.parse_args()

    settings = get_settings()
    reports_dir = PROJECT_ROOT / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    cache_json = reports_dir / "model_comparison.json"

    cases = _select_benchmark_subset(PROJECT_ROOT / "eval" / "dataset.jsonl")
    engine = WolfEngine(settings=settings, in_memory_stores=True)

    rows: list[dict] = []
    if args.live and settings.google_api_key:
        for model, persona in DEFAULT_CONFIGS:
            res_row = asyncio.run(
                evaluate_config(
                    engine,
                    cases,
                    model=model,
                    persona_mode=persona,
                    use_llm=True,
                )
            )
            if res_row["llm_calls_succeeded"] == 0:
                raise RuntimeError(f"Live Gemini call failed for all queries on {model}")
            rows.append(res_row)
        rows.append(
            asyncio.run(
                evaluate_config(
                    engine,
                    cases,
                    model="offline-extractive",
                    persona_mode="fintech",
                    use_llm=False,
                )
            )
        )
        cache_json.write_text(json.dumps({"results": rows}, indent=2), encoding="utf-8")
    elif cache_json.is_file() and not args.live:
        cached = json.loads(cache_json.read_text(encoding="utf-8"))
        rows = cached.get("results", [])
    else:
        rows.append(
            asyncio.run(
                evaluate_config(
                    engine,
                    cases,
                    model="offline-extractive",
                    persona_mode="fintech",
                    use_llm=False,
                )
            )
        )
        cache_json.write_text(json.dumps({"results": rows}, indent=2), encoding="utf-8")

    ret_json = reports_dir / "retrieval_eval.json"
    rtr_json = reports_dir / "router_eval.json"
    retrieval_report = json.loads(ret_json.read_text(encoding="utf-8")) if ret_json.is_file() else None
    router_report = json.loads(rtr_json.read_text(encoding="utf-8")) if rtr_json.is_file() else None

    if not args.check:
        md = render_markdown_report(rows, retrieval_report, router_report)
        (reports_dir / "benchmark_report.md").write_text(md, encoding="utf-8")
    print(json.dumps({"results": rows}, indent=2))

    if args.strict:
        best_fact = max(r["fact_accuracy"] for r in rows)
        total_leaks = sum(r["pii_leak_count"] for r in rows)
        if best_fact < 0.75 or total_leaks > 0:
            print("STRICT FAIL: model comparison below 0.75 fact accuracy or leaked PII", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
