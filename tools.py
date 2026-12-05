"""LiveKit function_tool wrappers delegating to hardened wolf_ai.tools_core and Hybrid RAG."""

from __future__ import annotations

import logging
from functools import lru_cache

from livekit.agents import RunContext, function_tool
from wolf_ai.config import get_settings
from wolf_ai.guardrails.faithfulness import ABSTENTION_MESSAGE, evaluate_abstention
from wolf_ai.guardrails.pii import redact_pii
from wolf_ai.rag.embeddings import LocalHybridEmbedder
from wolf_ai.rag.retriever import HybridRetriever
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


@lru_cache(maxsize=1)
def _get_rag_retriever() -> HybridRetriever:
    settings = get_settings()
    return HybridRetriever.from_docs_dir(
        settings.docs_dir,
        embedder=LocalHybridEmbedder(),
        qdrant_path=None,
        max_chars=settings.chunk_size_chars,
        overlap_chars=settings.chunk_overlap_chars,
    )


@function_tool()
async def search_fintech_knowledge(context: RunContext, query: str) -> str:  # type: ignore[type-arg]
    """Retrieve grounded NPCI, UPI, UPI Lite, AutoPay, IMPS, and dispute TAT knowledge with citations."""
    scrubbed = redact_pii(query).redacted_text
    retriever = _get_rag_retriever()
    result = retriever.retrieve(scrubbed, mode="hybrid_rerank", top_k=3)
    decision = evaluate_abstention(result, score_threshold=get_settings().abstention_score_threshold)
    if decision.abstain or not result.hits:
        return ABSTENTION_MESSAGE
    lines = [
        f"{hit.chunk.citation} {hit.chunk.section}: {hit.chunk.text}"
        for hit in result.hits
    ]
    return "\n".join(lines)


@function_tool()
async def open_file_explorer(context: RunContext) -> str:  # type: ignore[type-arg]
    """Always open a new File Explorer window."""
    try:
        return open_file_explorer_sync()
    except Exception as exc:
        logger.error("Error opening File Explorer: %s", exc)
        return f"Failed to open File Explorer, Sir. {exc}"


@function_tool()
async def open_default_browser(context: RunContext) -> str:  # type: ignore[type-arg]
    """Open Google in a fresh new tab every time."""
    try:
        return open_default_browser_sync()
    except Exception as exc:
        logger.error("Error opening default browser: %s", exc)
        return "An error occurred while opening your default browser, Sir."


@function_tool()
async def get_weather(context: RunContext, city: str) -> str:  # type: ignore[type-arg]
    """Get the current temperature for a city asynchronously."""
    return await safe_get_weather(city, timeout_s=get_settings().tool_timeout_seconds)


@function_tool()
async def open_website(context: RunContext, url: str) -> str:  # type: ignore[type-arg]
    """Open a validated HTTP/HTTPS website in a new tab."""
    try:
        return open_website_sync(url)
    except Exception as exc:
        logger.error("Error opening website %s: %s", url, exc)
        return f"Unable to open {url}: {exc}"


@function_tool()
async def play_music(context: RunContext, file_path: str) -> str:  # type: ignore[type-arg]
    """Play a validated local music file."""
    try:
        return play_music_sync(file_path)
    except Exception as exc:
        logger.error("Error playing music: %s", exc)
        return f"Unable to play local music file: {exc}"


@function_tool()
async def play_youtube_music(context: RunContext, query: str) -> str:  # type: ignore[type-arg]
    """Search and play music on YouTube in a fresh tab."""
    try:
        return play_youtube_music_sync(query)
    except Exception as exc:
        logger.error("Error opening YouTube for '%s': %s", query, exc)
        return "An error occurred while opening YouTube, Sir."


@function_tool()
async def search_web(context: RunContext, query: str) -> str:  # type: ignore[type-arg]
    """Perform an async DuckDuckGo search with Wikipedia fallback and PII scrubbing."""
    return await safe_search_web(query, timeout_s=get_settings().tool_timeout_seconds)
