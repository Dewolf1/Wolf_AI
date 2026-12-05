"""In-memory semantic cache for low-latency repeat voice FAQ responses."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from wolf_ai.rag.embeddings import EmbeddingBackend, LocalHybridEmbedder


@dataclass(frozen=True)
class CacheEntry:
    """Cached answer entry with its normalized embedding and citations."""

    query: str
    embedding: np.ndarray
    answer: str
    citations: tuple[str, ...]
    created_at: float


@dataclass(frozen=True)
class CacheLookupResult:
    """Result of querying the semantic cache."""

    hit: bool
    similarity: float
    entry: CacheEntry | None
    lookup_ms: float


class SemanticCache:
    """Cosine-similarity semantic FAQ cache."""

    def __init__(
        self,
        *,
        embedder: EmbeddingBackend | None = None,
        threshold: float = 0.92,
        max_entries: int = 256,
    ) -> None:
        self.embedder = embedder or LocalHybridEmbedder()
        self.threshold = threshold
        self.max_entries = max_entries
        self._entries: list[CacheEntry] = []

    def lookup(self, query: str) -> CacheLookupResult:
        t0 = time.perf_counter()
        if not self._entries or not (query or "").strip():
            return CacheLookupResult(
                hit=False,
                similarity=0.0,
                entry=None,
                lookup_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        q_vec = self.embedder.embed_query(query)
        best_sim = -1.0
        best_entry: CacheEntry | None = None
        for entry in self._entries:
            sim = float(np.dot(q_vec, entry.embedding))
            if sim > best_sim:
                best_sim = sim
                best_entry = entry

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        if best_entry is not None and best_sim >= self.threshold:
            return CacheLookupResult(
                hit=True,
                similarity=round(best_sim, 4),
                entry=best_entry,
                lookup_ms=elapsed_ms,
            )
        return CacheLookupResult(
            hit=False,
            similarity=round(max(0.0, best_sim), 4),
            entry=None,
            lookup_ms=elapsed_ms,
        )

    def put(self, query: str, answer: str, citations: tuple[str, ...]) -> None:
        if not (query or "").strip() or not (answer or "").strip():
            return
        vec = self.embedder.embed_query(query)
        if len(self._entries) >= self.max_entries:
            self._entries.pop(0)
        self._entries.append(
            CacheEntry(
                query=query,
                embedding=vec,
                answer=answer,
                citations=citations,
                created_at=time.time(),
            )
        )

    def clear(self) -> None:
        self._entries.clear()

