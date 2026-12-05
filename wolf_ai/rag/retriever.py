"""Hybrid Qdrant + BM25 + RRF + Rerank retriever with voice-friendly citations."""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from qdrant_client import QdrantClient, models
from rank_bm25 import BM25Okapi

from wolf_ai.rag.asr_normalizer import normalize_asr_query
from wolf_ai.rag.chunker import DocumentChunk, load_corpus
from wolf_ai.rag.embeddings import EmbeddingBackend, LocalHybridEmbedder

RetrievalMode = Literal["bm25", "dense", "hybrid", "hybrid_rerank"]

_TOKEN_RE = re.compile(r"\*99#|[a-z0-9]+\+1|[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "if", "in", "is", "it", "my", "of", "on",
    "or", "the", "to", "what", "when", "where", "which", "who", "why", "with",
}


def tokenize_fintech(text: str) -> list[str]:
    """Tokenize text while preserving fintech tokens like *99#, T+1, 123pay."""
    return _TOKEN_RE.findall((text or "").lower())


def _content_tokens(text: str) -> set[str]:
    return {tok for tok in tokenize_fintech(text) if tok not in _STOPWORDS and len(tok) > 1}


@dataclass(frozen=True)
class ScoredChunk:
    """Retrieved chunk together with stage score and normalized score."""

    chunk: DocumentChunk
    score: float
    dense_score: float = 0.0
    bm25_score: float = 0.0


@dataclass(frozen=True)
class RetrievalResult:
    """Output from HybridRetriever.retrieve."""

    original_query: str
    normalized_query: str
    applied_asr_rules: tuple[str, ...]
    mode: RetrievalMode
    hits: tuple[ScoredChunk, ...]
    retrieve_ms: float
    rerank_ms: float

    @property
    def top_score(self) -> float:
        return self.hits[0].score if self.hits else 0.0

    @property
    def citations(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(hit.chunk.citation for hit in self.hits))


class HybridRetriever:
    """Qdrant vector store + BM25 lexical index + Reciprocal Rank Fusion + reranker."""

    COLLECTION_NAME = "wolf_fintech_docs"

    def __init__(
        self,
        chunks: list[DocumentChunk],
        *,
        embedder: EmbeddingBackend | None = None,
        qdrant_path: Path | None = None,
    ) -> None:
        self.chunks = list(chunks)
        self.embedder: EmbeddingBackend = embedder or LocalHybridEmbedder()
        self._chunk_by_id = {c.chunk_id: c for c in self.chunks}
        self._id_to_idx = {c.chunk_id: i for i, c in enumerate(self.chunks)}

        # BM25 index
        self._tokenized_corpus = [tokenize_fintech(c.indexed_text) for c in self.chunks]
        self._bm25 = BM25Okapi(self._tokenized_corpus) if self.chunks else None

        # Qdrant vector store (in-memory or local path)
        if qdrant_path is not None:
            qdrant_path.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(qdrant_path))
        else:
            self._client = QdrantClient(":memory:")
        self._index_qdrant()

    @classmethod
    def from_docs_dir(
        cls,
        docs_dir: Path,
        *,
        embedder: EmbeddingBackend | None = None,
        qdrant_path: Path | None = None,
        max_chars: int = 700,
        overlap_chars: int = 120,
    ) -> HybridRetriever:
        chunks = load_corpus(docs_dir, max_chars=max_chars, overlap_chars=overlap_chars)
        return cls(chunks, embedder=embedder, qdrant_path=qdrant_path)

    def _index_qdrant(self) -> None:
        if not self.chunks:
            return
        texts = [c.indexed_text for c in self.chunks]
        vectors = self.embedder.embed_documents(texts)
        dim = int(vectors.shape[1])

        if self._client.collection_exists(self.COLLECTION_NAME):
            self._client.delete_collection(self.COLLECTION_NAME)

        self._client.create_collection(
            collection_name=self.COLLECTION_NAME,
            vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE),
        )
        points = [
            models.PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk.chunk_id)),
                vector=vectors[idx].tolist(),
                payload={
                    "chunk_id": chunk.chunk_id,
                    "doc_id": chunk.doc_id,
                    "doc_title": chunk.doc_title,
                    "section": chunk.section,
                    "source_url": chunk.source_url,
                },
            )
            for idx, chunk in enumerate(self.chunks)
        ]
        self._client.upsert(collection_name=self.COLLECTION_NAME, points=points)

    def _dense_search(self, query: str, limit: int) -> list[tuple[DocumentChunk, float]]:
        if not self.chunks:
            return []
        q_vec = self.embedder.embed_query(query)
        response = self._client.query_points(
            collection_name=self.COLLECTION_NAME,
            query=q_vec.tolist(),
            limit=limit,
            with_payload=True,
        )
        results: list[tuple[DocumentChunk, float]] = []
        for point in response.points:
            chunk_id = (point.payload or {}).get("chunk_id")
            if chunk_id in self._chunk_by_id:
                results.append((self._chunk_by_id[chunk_id], float(point.score)))
        return results

    def _bm25_search(self, query: str, limit: int) -> list[tuple[DocumentChunk, float]]:
        if not self.chunks or self._bm25 is None:
            return []
        q_tokens = tokenize_fintech(query)
        if not q_tokens:
            return []
        raw_scores = self._bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(self.chunks)), key=lambda i: raw_scores[i], reverse=True)
        out: list[tuple[DocumentChunk, float]] = []
        for idx in ranked_indices[:limit]:
            score = float(raw_scores[idx])
            if score > 0.0:
                out.append((self.chunks[idx], score))
        return out

    def _rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
    ) -> list[ScoredChunk]:
        """Score candidates via token coverage, title/section exactness, bigram & dense signals."""
        q_tokens = _content_tokens(query)
        q_tok_list = tokenize_fintech(query)
        q_bigrams = {
            f"{q_tok_list[i]} {q_tok_list[i + 1]}" for i in range(len(q_tok_list) - 1)
        }

        reranked: list[ScoredChunk] = []
        for item in candidates:
            chunk = item.chunk
            doc_tokens = _content_tokens(chunk.indexed_text)
            header_tokens = _content_tokens(f"{chunk.doc_title} {chunk.section}")

            token_recall = (len(q_tokens & doc_tokens) / len(q_tokens)) if q_tokens else 0.0
            header_match = (len(q_tokens & header_tokens) / len(q_tokens)) if q_tokens else 0.0

            doc_tok_list = tokenize_fintech(chunk.indexed_text)
            doc_bigrams = {
                f"{doc_tok_list[i]} {doc_tok_list[i + 1]}" for i in range(len(doc_tok_list) - 1)
            }
            bigram_match = (len(q_bigrams & doc_bigrams) / len(q_bigrams)) if q_bigrams else 0.0

            # Normalize BM25 roughly to [0, 1] for combination
            bm25_norm = item.bm25_score / (item.bm25_score + 6.0) if item.bm25_score > 0 else 0.0
            dense_norm = max(0.0, min(1.0, item.dense_score))

            combined = (
                0.34 * token_recall
                + 0.24 * dense_norm
                + 0.18 * header_match
                + 0.14 * bm25_norm
                + 0.10 * bigram_match
            )
            reranked.append(
                ScoredChunk(
                    chunk=chunk,
                    score=round(combined, 6),
                    dense_score=item.dense_score,
                    bm25_score=item.bm25_score,
                )
            )
        reranked.sort(key=lambda x: x.score, reverse=True)
        return reranked

    def retrieve(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid_rerank",
        top_k: int = 3,
        candidate_k: int = 8,
        normalize_asr: bool = True,
    ) -> RetrievalResult:
        """Retrieve relevant chunks using the requested retrieval mode."""
        t0 = time.perf_counter()
        norm_res = normalize_asr_query(query) if normalize_asr else None
        effective_query = norm_res.normalized_query if norm_res else (query or "").strip()
        applied_rules = norm_res.applied_rules if norm_res else ()

        if not effective_query or not self.chunks:
            return RetrievalResult(
                original_query=query,
                normalized_query=effective_query,
                applied_asr_rules=applied_rules,
                mode=mode,
                hits=(),
                retrieve_ms=0.0,
                rerank_ms=0.0,
            )

        dense_hits = self._dense_search(effective_query, limit=candidate_k) if mode != "bm25" else []
        bm25_hits = self._bm25_search(effective_query, limit=candidate_k) if mode != "dense" else []

        dense_map = {chunk.chunk_id: score for chunk, score in dense_hits}
        bm25_map = {chunk.chunk_id: score for chunk, score in bm25_hits}

        if mode == "bm25":
            candidates = [
                ScoredChunk(
                    chunk=chunk,
                    score=round(score / (score + 6.0), 6),
                    bm25_score=score,
                )
                for chunk, score in bm25_hits
            ]
        elif mode == "dense":
            candidates = [
                ScoredChunk(chunk=chunk, score=round(max(0.0, score), 6), dense_score=score)
                for chunk, score in dense_hits
            ]
        else:
            # Reciprocal Rank Fusion (RRF, k=60)
            rrf_k = 60.0
            fused_scores: dict[str, float] = {}
            for rank, (chunk, _) in enumerate(dense_hits, start=1):
                fused_scores[chunk.chunk_id] = fused_scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)
            for rank, (chunk, _) in enumerate(bm25_hits, start=1):
                fused_scores[chunk.chunk_id] = fused_scores.get(chunk.chunk_id, 0.0) + 1.0 / (rrf_k + rank)

            candidates = [
                ScoredChunk(
                    chunk=self._chunk_by_id[cid],
                    score=round(fused_scores[cid], 6),
                    dense_score=dense_map.get(cid, 0.0),
                    bm25_score=bm25_map.get(cid, 0.0),
                )
                for cid in sorted(fused_scores, key=lambda k: fused_scores[k], reverse=True)
            ]

        retrieve_ms = (time.perf_counter() - t0) * 1000.0
        rerank_ms = 0.0
        if mode == "hybrid_rerank" and candidates:
            r0 = time.perf_counter()
            candidates = self._rerank(effective_query, candidates)
            rerank_ms = (time.perf_counter() - r0) * 1000.0

        return RetrievalResult(
            original_query=query,
            normalized_query=effective_query,
            applied_asr_rules=applied_rules,
            mode=mode,
            hits=tuple(candidates[:top_k]),
            retrieve_ms=round(retrieve_ms, 3),
            rerank_ms=round(rerank_ms, 3),
        )

