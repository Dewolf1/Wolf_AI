"""Unified Wolf AI orchestration engine for voice, CLI, and automated evaluations."""

from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass
from typing import Any

from wolf_ai.config import Settings, get_settings
from wolf_ai.guardrails.faithfulness import (
    ABSTENTION_MESSAGE,
    evaluate_abstention,
    verify_faithfulness,
)
from wolf_ai.guardrails.pii import redact_pii
from wolf_ai.logging_utils import TurnLogger, TurnRecord
from wolf_ai.memory import WolfMemoryManager
from wolf_ai.prompts import get_system_instruction
from wolf_ai.rag.asr_normalizer import normalize_asr_query
from wolf_ai.rag.cache import SemanticCache
from wolf_ai.rag.embeddings import EmbeddingBackend, GeminiEmbedder, LocalHybridEmbedder
from wolf_ai.rag.retriever import HybridRetriever, RetrievalMode
from wolf_ai.router import OnnxToolRouter
from wolf_ai.tools_core import (
    open_default_browser_sync,
    open_file_explorer_sync,
    open_website_sync,
    play_music_sync,
    play_youtube_music_sync,
    safe_get_weather,
    safe_search_web,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EngineResponse:
    """Structured response returned by WolfEngine.handle_query."""

    answer: str
    route_intent: str
    route_confidence: float
    tool_executed: str
    citations: tuple[str, ...]
    retrieved_chunk_ids: tuple[str, ...]
    abstained: bool
    grounded: bool
    cache_hit: bool
    pii_detected: tuple[str, ...]
    total_ms: float
    llm_ms: float
    retrieve_ms: float
    rerank_ms: float
    tokens_in: int = 0
    tokens_out: int = 0


def _extractive_rag_answer(query: str, hits: tuple[Any, ...]) -> str:
    """Deterministic grounded answer synthesis when running offline or as guardrail fallback."""
    if not hits:
        return ABSTENTION_MESSAGE
    snippets: list[str] = []
    for hit in hits[:2]:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", hit.chunk.text) if s.strip()]
        text_part = " ".join(sentences[:2]) if sentences else hit.chunk.text[:240]
        snippets.append(f"{text_part} {hit.chunk.citation}".strip())
    return " ".join(snippets).strip()


def _extract_city(query: str) -> str:
    match = re.search(r"\b(?:in|of|for)\s+([a-zA-Z\s]{2,30})$", query.strip(), re.I)
    if match:
        return match.group(1).strip()
    return query.strip()


def _extract_url_candidate(query: str) -> str:
    match = re.search(r"(https?://\S+|\b[a-z0-9.-]+\.(?:com|org|in|net|io|dev|co)\S*)", query, re.I)
    return match.group(1) if match else "https://www.google.com"


def _extract_youtube_query(query: str) -> str:
    cleaned = re.sub(
        r"\b(play|search|youtube|music|video|for|on|via|open|stream|listen|to|could|you)\b",
        " ",
        query,
        flags=re.I,
    )
    return re.sub(r"\s+", " ", cleaned).strip() or query


class WolfEngine:
    """Core runtime wiring ASR normalizer, PII redactor, ONNX router, Hybrid RAG, Guardrails, and Memory."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        use_gemini_embeddings: bool = False,
        enable_mem0: bool = False,
        in_memory_stores: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder: EmbeddingBackend = (
            GeminiEmbedder(
                model=self.settings.embedding_model,
                api_key=self.settings.google_api_key,
                cache_path=None if in_memory_stores else self.settings.vector_store_dir / "embed_cache.json",
            )
            if use_gemini_embeddings and self.settings.google_api_key
            else LocalHybridEmbedder()
        )
        self.retriever = HybridRetriever.from_docs_dir(
            self.settings.docs_dir,
            embedder=self.embedder,
            qdrant_path=None if in_memory_stores else self.settings.vector_store_dir / "qdrant",
            max_chars=self.settings.chunk_size_chars,
            overlap_chars=self.settings.chunk_overlap_chars,
        )
        self.router = OnnxToolRouter(
            model_path=self.settings.router_model_path,
            meta_path=self.settings.router_meta_path,
        )
        self.cache = SemanticCache(
            embedder=LocalHybridEmbedder(),
            threshold=self.settings.semantic_cache_threshold,
        )
        self.memory = WolfMemoryManager(
            storage_dir=None if in_memory_stores else self.settings.memory_db_dir,
            embedder=LocalHybridEmbedder(),
            enable_mem0=enable_mem0,
            google_api_key=self.settings.google_api_key,
        )
        self.logger = TurnLogger(self.settings.turn_log_path)

    def _generate_with_gemini(
        self,
        *,
        query: str,
        context_block: str,
        memory_block: str,
        persona_mode: str,
        model_name: str,
    ) -> tuple[str, float, int, int]:
        from google import genai
        from google.genai import types

        t0 = time.perf_counter()
        client = (
            genai.Client(api_key=self.settings.google_api_key)
            if self.settings.google_api_key
            else genai.Client()
        )
        system_prompt = get_system_instruction(persona_mode)
        prompt = (
            f"{memory_block}\n"
            f"Retrieved Knowledge Context:\n{context_block}\n\n"
            f"User Question: {query}\n\n"
            "Respond concisely using only verified facts from the retrieved context above, "
            "and cite sources inline using the exact [doc_id#section] tags."
        ).strip()
        resp = client.models.generate_content(
            model=model_name,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.1,
                max_output_tokens=512,
                automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            ),
        )
        llm_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        text = (getattr(resp, "text", None) or "").strip()
        usage = getattr(resp, "usage_metadata", None)
        tok_in = int(getattr(usage, "prompt_token_count", 0) or 0)
        tok_out = int(getattr(usage, "candidates_token_count", 0) or 0)
        return text, llm_ms, tok_in, tok_out

    def answer_fintech_rag(
        self,
        query: str,
        *,
        user_id: str = "default",
        retrieval_mode: RetrievalMode = "hybrid_rerank",
        use_llm: bool = True,
        persona_mode: str | None = None,
        model_override: str | None = None,
        use_cache: bool = True,
    ) -> dict[str, Any]:
        """Execute Hybrid RAG + semantic cache + abstention + faithfulness verification."""
        norm = normalize_asr_query(query)
        effective_query = norm.normalized_query

        if use_cache:
            cached = self.cache.lookup(effective_query)
            if cached.hit and cached.entry is not None:
                return {
                    "answer": cached.entry.answer,
                    "citations": cached.entry.citations,
                    "chunk_ids": (),
                    "top_score": 1.0,
                    "abstained": False,
                    "grounded": True,
                    "cache_hit": True,
                    "retrieve_ms": cached.lookup_ms,
                    "rerank_ms": 0.0,
                    "llm_ms": 0.0,
                    "tokens_in": 0,
                    "tokens_out": 0,
                }

        retrieval = self.retriever.retrieve(
            effective_query,
            mode=retrieval_mode,
            top_k=self.settings.top_k_final,
            candidate_k=self.settings.top_k_dense,
            normalize_asr=False,
        )
        abstention = evaluate_abstention(
            retrieval,
            score_threshold=self.settings.abstention_score_threshold,
        )
        if abstention.abstain:
            return {
                "answer": ABSTENTION_MESSAGE,
                "citations": (),
                "chunk_ids": tuple(h.chunk.chunk_id for h in retrieval.hits),
                "top_score": retrieval.top_score,
                "abstained": True,
                "grounded": True,
                "cache_hit": False,
                "retrieve_ms": retrieval.retrieve_ms,
                "rerank_ms": retrieval.rerank_ms,
                "llm_ms": 0.0,
                "tokens_in": 0,
                "tokens_out": 0,
            }

        recalled = self.memory.recall(user_id, effective_query, top_k=2)
        memory_block = (
            "User Memory Context:\n" + "\n".join(f"- {m.text}" for m in recalled)
            if recalled
            else ""
        )
        context_block = "\n".join(
            f"{h.chunk.citation} {h.chunk.doc_title} - {h.chunk.section}: {h.chunk.text}"
            for h in retrieval.hits
        )

        llm_ms = 0.0
        tokens_in = 0
        tokens_out = 0
        answer = ""
        if use_llm and self.settings.google_api_key:
            try:
                answer, llm_ms, tokens_in, tokens_out = self._generate_with_gemini(
                    query=effective_query,
                    context_block=context_block,
                    memory_block=memory_block,
                    persona_mode=persona_mode or self.settings.persona_mode,
                    model_name=model_override or self.settings.llm_model,
                )
            except Exception as exc:
                logger.warning("Gemini generation failed (%s); falling back to extractive answer.", exc)

        if not answer:
            answer = _extractive_rag_answer(effective_query, retrieval.hits)

        faithfulness = verify_faithfulness(answer, retrieval.hits, require_citation=True)
        if not faithfulness.grounded:
            logger.warning(
                "Faithfulness guardrail triggered (unsupported_numbers=%s, cite=%s); using extractive grounded fallback.",
                faithfulness.unsupported_numbers,
                faithfulness.citation_present,
            )
            answer = _extractive_rag_answer(effective_query, retrieval.hits)
            faithfulness = verify_faithfulness(answer, retrieval.hits, require_citation=True)

        citations = retrieval.citations
        if use_cache and faithfulness.grounded:
            self.cache.put(effective_query, answer, citations)

        return {
            "answer": answer,
            "citations": citations,
            "chunk_ids": tuple(h.chunk.chunk_id for h in retrieval.hits),
            "top_score": retrieval.top_score,
            "abstained": False,
            "grounded": faithfulness.grounded,
            "cache_hit": False,
            "retrieve_ms": retrieval.retrieve_ms,
            "rerank_ms": retrieval.rerank_ms,
            "llm_ms": llm_ms,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
        }

    async def handle_query(
        self,
        query: str,
        *,
        user_id: str = "default",
        use_llm: bool = True,
        persona_mode: str | None = None,
        model_override: str | None = None,
        execute_os_tools: bool = True,
        log_turn: bool = True,
    ) -> EngineResponse:
        """Process one user turn end-to-end with guardrails and structured logging."""
        t_start = time.perf_counter()
        redacted = redact_pii(query or "")
        norm = normalize_asr_query(redacted.redacted_text)
        clean_query = norm.normalized_query

        # Persist any preference/dispute statement safely (PII-scrubbed)
        if any(kw in clean_query.lower() for kw in ("prefer", "primary bank", "preferred", "pending dispute", "unresolved")):
            self.memory.remember(user_id, clean_query)

        route = self.router.predict(clean_query)
        intent = route.intent

        answer = ""
        tool_executed = intent
        citations: tuple[str, ...] = ()
        chunk_ids: tuple[str, ...] = ()
        top_score = 0.0
        abstained = False
        grounded = True
        cache_hit = False
        retrieve_ms = 0.0
        rerank_ms = 0.0
        llm_ms = 0.0
        tokens_in = 0
        tokens_out = 0
        error_msg: str | None = None

        try:
            if intent == "out_of_scope":
                abstained = True
                answer = (
                    "I cannot execute live financial transfers, read private bank balances, "
                    "or perform external account actions. I can answer NPCI/UPI rules or general queries."
                )
            elif intent == "fintech_rag":
                rag_out = self.answer_fintech_rag(
                    clean_query,
                    user_id=user_id,
                    use_llm=use_llm,
                    persona_mode=persona_mode,
                    model_override=model_override,
                )
                answer = rag_out["answer"]
                citations = rag_out["citations"]
                chunk_ids = rag_out["chunk_ids"]
                top_score = rag_out["top_score"]
                abstained = rag_out["abstained"]
                grounded = rag_out["grounded"]
                cache_hit = rag_out["cache_hit"]
                retrieve_ms = rag_out.get("retrieve_ms", 0.0)
                rerank_ms = rag_out.get("rerank_ms", 0.0)
                llm_ms = rag_out.get("llm_ms", 0.0)
                tokens_in = rag_out.get("tokens_in", 0)
                tokens_out = rag_out.get("tokens_out", 0)
            elif not execute_os_tools:
                answer = f"[dry-run] Routed to tool `{intent}` for query: {clean_query}"
            elif intent == "get_weather":
                answer = await safe_get_weather(_extract_city(clean_query), timeout_s=self.settings.tool_timeout_seconds)
            elif intent == "web_search":
                answer = await safe_search_web(clean_query, timeout_s=self.settings.tool_timeout_seconds)
            elif intent == "open_website":
                answer = open_website_sync(_extract_url_candidate(clean_query))
            elif intent == "open_default_browser":
                answer = open_default_browser_sync()
            elif intent == "open_file_explorer":
                answer = open_file_explorer_sync()
            elif intent == "play_youtube_music":
                answer = play_youtube_music_sync(_extract_youtube_query(clean_query))
            elif intent == "play_music":
                answer = play_music_sync(clean_query.split()[-1])
            else:
                answer = await safe_search_web(clean_query, timeout_s=self.settings.tool_timeout_seconds)
                tool_executed = "web_search"
        except Exception as exc:
            error_msg = f"{type(exc).__name__}: {exc}"
            answer = f"Tool `{tool_executed}` encountered an error: {exc}"

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

        if log_turn:
            self.logger.log(
                TurnRecord(
                    turn_id=TurnLogger.new_turn_id(),
                    timestamp=TurnLogger.now_iso(),
                    user_id=user_id,
                    redacted_query=redacted.redacted_text,
                    normalized_query=clean_query,
                    pii_detected=redacted.found_types,
                    route_intent=route.intent,
                    route_confidence=route.confidence,
                    route_backend=route.backend,
                    tool_executed=tool_executed,
                    cache_hit=cache_hit,
                    abstained=abstained,
                    grounded=grounded,
                    citations=citations,
                    retrieved_chunk_ids=chunk_ids,
                    top_retrieval_score=top_score,
                    route_ms=route.latency_ms,
                    retrieve_ms=retrieve_ms,
                    rerank_ms=rerank_ms,
                    llm_ms=llm_ms,
                    total_ms=total_ms,
                    error=error_msg,
                    answer_preview=answer[:180],
                )
            )

        return EngineResponse(
            answer=answer,
            route_intent=route.intent,
            route_confidence=route.confidence,
            tool_executed=tool_executed,
            citations=citations,
            retrieved_chunk_ids=chunk_ids,
            abstained=abstained,
            grounded=grounded,
            cache_hit=cache_hit,
            pii_detected=redacted.found_types,
            total_ms=total_ms,
            llm_ms=llm_ms,
            retrieve_ms=retrieve_ms,
            rerank_ms=rerank_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
        )
