"""Evaluate retrieval modes (BM25, Dense, Hybrid RRF, Hybrid+Rerank), ASR normalization, and abstention."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from wolf_ai.config import get_settings  # noqa: E402
from wolf_ai.guardrails.faithfulness import evaluate_abstention  # noqa: E402
from wolf_ai.guardrails.pii import redact_pii  # noqa: E402
from wolf_ai.rag.embeddings import GeminiEmbedder, LocalHybridEmbedder  # noqa: E402
from wolf_ai.rag.retriever import HybridRetriever, RetrievalMode  # noqa: E402


def load_eval_cases(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def score_retrieval_mode(
    retriever: HybridRetriever,
    cases: list[dict],
    *,
    mode: RetrievalMode,
    normalize_asr: bool,
    k: int = 5,
) -> dict[str, float]:
    recall_1 = 0
    recall_3 = 0
    recall_k = 0
    mrr_sum = 0.0
    latencies: list[float] = []

    for case in cases:
        expected = set(case["expected_chunks"])
        scrubbed_query = redact_pii(case["query"]).redacted_text
        res = retriever.retrieve(
            scrubbed_query,
            mode=mode,
            top_k=k,
            candidate_k=8,
            normalize_asr=normalize_asr,
        )
        latencies.append(res.retrieve_ms + res.rerank_ms)
        retrieved_ids = [hit.chunk.chunk_id for hit in res.hits]

        if any(cid in expected for cid in retrieved_ids[:1]):
            recall_1 += 1
        if any(cid in expected for cid in retrieved_ids[:3]):
            recall_3 += 1
        if any(cid in expected for cid in retrieved_ids[:k]):
            recall_k += 1

        rr = 0.0
        for rank, cid in enumerate(retrieved_ids[:k], start=1):
            if cid in expected:
                rr = 1.0 / rank
                break
        mrr_sum += rr

    n = max(1, len(cases))
    return {
        "count": len(cases),
        "recall_at_1": round(recall_1 / n, 4),
        "recall_at_3": round(recall_3 / n, 4),
        f"recall_at_{k}": round(recall_k / n, 4),
        "mrr_at_5": round(mrr_sum / n, 4),
        "p50_ms": round(float(np.percentile(latencies, 50)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
    }


def evaluate_abstention_slice(
    retriever: HybridRetriever,
    answerable_cases: list[dict],
    trap_cases: list[dict],
    score_threshold: float,
) -> dict[str, float]:
    trap_abstained = 0
    for case in trap_cases:
        res = retriever.retrieve(case["query"], mode="hybrid_rerank", top_k=3)
        if evaluate_abstention(res, score_threshold=score_threshold).abstain:
            trap_abstained += 1

    false_abstains = 0
    for case in answerable_cases:
        scrubbed_query = redact_pii(case["query"]).redacted_text
        res = retriever.retrieve(scrubbed_query, mode="hybrid_rerank", top_k=3)
        if evaluate_abstention(res, score_threshold=score_threshold).abstain:
            false_abstains += 1

    return {
        "trap_count": len(trap_cases),
        "abstention_accuracy": round(trap_abstained / max(1, len(trap_cases)), 4),
        "hallucination_bypass_rate": round(1.0 - (trap_abstained / max(1, len(trap_cases))), 4),
        "false_abstention_rate": round(false_abstains / max(1, len(answerable_cases)), 4),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Wolf AI Hybrid RAG ablation benchmarks")
    parser.add_argument("--strict", action="store_true", help="Fail if thresholds are not met")
    parser.add_argument("--check", action="store_true", help="Validate without modifying tracked report files")
    parser.add_argument("--gemini-embeddings", action="store_true", help="Use Gemini embeddings with disk cache")
    args = parser.parse_args()

    settings = get_settings()
    cases = load_eval_cases(PROJECT_ROOT / "eval" / "dataset.jsonl")
    rag_cases = [c for c in cases if c["slice"] in {"clean_rag", "asr_noisy_rag", "pii_guardrail"}]
    asr_cases = [c for c in cases if c["slice"] == "asr_noisy_rag"]
    trap_cases = [c for c in cases if c["slice"] == "trap_abstention"]

    embedder = (
        GeminiEmbedder(
            model=settings.embedding_model,
            api_key=settings.google_api_key,
            cache_path=settings.vector_store_dir / "eval_embed_cache.json",
        )
        if args.gemini_embeddings and settings.google_api_key
        else LocalHybridEmbedder()
    )
    retriever = HybridRetriever.from_docs_dir(
        settings.docs_dir,
        embedder=embedder,
        qdrant_path=None,
        max_chars=settings.chunk_size_chars,
        overlap_chars=settings.chunk_overlap_chars,
    )

    modes: tuple[RetrievalMode, ...] = ("bm25", "dense", "hybrid", "hybrid_rerank")
    ablation = {
        mode: score_retrieval_mode(retriever, rag_cases, mode=mode, normalize_asr=True)
        for mode in modes
    }
    asr_without_norm = score_retrieval_mode(
        retriever, asr_cases, mode="hybrid_rerank", normalize_asr=False
    )
    asr_with_norm = score_retrieval_mode(
        retriever, asr_cases, mode="hybrid_rerank", normalize_asr=True
    )
    abstention_metrics = evaluate_abstention_slice(
        retriever,
        answerable_cases=rag_cases,
        trap_cases=trap_cases,
        score_threshold=settings.abstention_score_threshold,
    )

    report = {
        "embedder": type(embedder).__name__,
        "rag_cases": len(rag_cases),
        "ablation": ablation,
        "asr_ablation": {
            "without_normalizer": asr_without_norm,
            "with_normalizer": asr_with_norm,
        },
        "abstention": abstention_metrics,
    }

    if not args.check:
        reports_dir = PROJECT_ROOT / "reports"
        reports_dir.mkdir(parents=True, exist_ok=True)
        (reports_dir / "retrieval_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))

    if args.strict:
        hr = ablation["hybrid_rerank"]
        if hr["recall_at_5"] < 0.85 or hr["mrr_at_5"] < 0.70:
            print("STRICT FAIL: hybrid_rerank below Recall@5 >= 0.85 or MRR@5 >= 0.70", file=sys.stderr)
            return 1
        if asr_with_norm["recall_at_5"] < asr_without_norm["recall_at_5"]:
            print("STRICT FAIL: ASR normalizer regressed noisy retrieval", file=sys.stderr)
            return 1
        if abstention_metrics["abstention_accuracy"] < 0.80:
            print("STRICT FAIL: trap abstention accuracy below 0.80", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
