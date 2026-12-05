"""Tests for UPI/NPCI corpus chunking, ASR normalizer, HybridRetriever, and SemanticCache."""

from __future__ import annotations

from pathlib import Path

from wolf_ai.rag.asr_normalizer import normalize_asr_query
from wolf_ai.rag.cache import SemanticCache
from wolf_ai.rag.chunker import load_corpus
from wolf_ai.rag.embeddings import GeminiEmbedder, LocalHybridEmbedder
from wolf_ai.rag.retriever import HybridRetriever

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "fintech_docs"


def test_corpus_chunks_loaded_with_citations() -> None:
    chunks = load_corpus(DOCS_DIR)
    assert len(chunks) >= 20
    assert all(c.doc_id and c.section and c.citation.startswith("[") for c in chunks)


def test_asr_normalizer_repairs_fintech_acronyms() -> None:
    res = normalize_asr_query("what is u p i light limit and t plus one reversal via n p c i")
    assert "UPI Lite" in res.normalized_query
    assert "T+1" in res.normalized_query
    assert "NPCI" in res.normalized_query
    assert len(res.applied_rules) >= 3


def test_hybrid_retriever_all_modes() -> None:
    retriever = HybridRetriever.from_docs_dir(DOCS_DIR, embedder=LocalHybridEmbedder(), qdrant_path=None)
    for mode in ("bm25", "dense", "hybrid", "hybrid_rerank"):
        res = retriever.retrieve("What is the UPI Lite maximum wallet balance limit?", mode=mode, top_k=3)
        assert len(res.hits) > 0
        top_ids = [h.chunk.chunk_id for h in res.hits]
        assert any(cid.startswith("upi_lite#") for cid in top_ids)


def test_semantic_cache_hit_and_miss() -> None:
    cache = SemanticCache(embedder=LocalHybridEmbedder(), threshold=0.90)
    cache.put(
        "What is the UPI Lite per transaction limit?",
        "UPI Lite allows up to INR 1,000 per transaction [upi_lite#per-transaction-and-wallet-balance-limits].",
        ("[upi_lite#per-transaction-and-wallet-balance-limits]",),
    )
    hit = cache.lookup("What is the UPI Lite per transaction limit?")
    assert hit.hit is True
    assert hit.entry is not None
    assert hit.lookup_ms < 50.0

    miss = cache.lookup("What is the weather in Chandigarh today?")
    assert miss.hit is False


def test_gemini_embedder_cache_and_offline_fallback(tmp_path: Path, monkeypatch) -> None:
    cache_file = tmp_path / "embed_cache.json"
    embedder = GeminiEmbedder(cache_path=cache_file, fallback_dim=128)
    calls = {"count": 0}

    def fake_api(texts: list[str]) -> list[list[float]]:
        calls["count"] += 1
        return [[1.0] + [0.0] * 127 for _ in texts]

    monkeypatch.setattr(embedder, "_call_api", fake_api)
    v1 = embedder.embed_query("UPI Lite limit")
    v2 = embedder.embed_query("UPI Lite limit")
    assert calls["count"] == 1
    assert v1.shape == (128,)
    assert float(v1[0]) == float(v2[0]) == 1.0

    # Offline error falls back gracefully to deterministic local embedder
    def failing_api(_: list[str]) -> list[list[float]]:
        raise RuntimeError("offline")

    monkeypatch.setattr(embedder, "_call_api", failing_api)
    v3 = embedder.embed_query("uncached query")
    assert v3.shape == (128,)

