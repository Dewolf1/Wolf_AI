"""Stateful user/session memory backed by Qdrant and optional Mem0 integration."""

from __future__ import annotations

import logging
import os
import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models

from wolf_ai.guardrails.pii import redact_pii
from wolf_ai.rag.embeddings import EmbeddingBackend, LocalHybridEmbedder

logger = logging.getLogger(__name__)

_FACT_EXTRACTORS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "preferred_upi_app",
        re.compile(
            r"\b(?:my\s+preferred|prefer|use|switch(?:\s+my\s+preferred)?\s+to)\s+(?:upi\s+app\s+(?:is|to)\s+)?(freecharge|phonepe|google\s*pay|gpay|paytm|bhim|cred|amazon\s*pay)\b",
            re.I,
        ),
    ),
    (
        "preferred_bank",
        re.compile(
            r"\b(?:my\s+(?:primary|preferred)?\s*bank\s+(?:is|account\s+is\s+with))\s+([a-zA-Z\s]{2,25}?)(?:[.,]|$)",
            re.I,
        ),
    ),
    (
        "pending_issue",
        re.compile(
            r"\b(?:pending|unresolved|open)\s+(?:dispute|issue|ticket|transaction)\s*(?:about|for|is)?\s*:?\s*(.+?)(?:[.,]|$)",
            re.I,
        ),
    ),
)


@dataclass(frozen=True)
class MemoryRecord:
    """A single persisted user memory entry."""

    memory_id: str
    user_id: str
    slot: str | None
    text: str
    score: float
    updated_at: float


class WolfMemoryManager:
    """Qdrant-backed session memory with slot contradiction resolution and optional Mem0 sync."""

    COLLECTION_NAME = "wolf_user_memory"

    def __init__(
        self,
        *,
        storage_dir: Path | None = None,
        embedder: EmbeddingBackend | None = None,
        enable_mem0: bool = False,
        google_api_key: str = "",
    ) -> None:
        self.embedder: EmbeddingBackend = embedder or LocalHybridEmbedder()
        self._mem0: Any = None

        if storage_dir is not None:
            storage_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("MEM0_DIR", str(storage_dir / "mem0_home"))
            self._client = QdrantClient(path=str(storage_dir / "qdrant_memory"))
        else:
            os.environ.setdefault("MEM0_DIR", "/tmp/wolf_mem0")
            self._client = QdrantClient(":memory:")

        self._ensure_collection()

        if enable_mem0 and google_api_key:
            self._init_mem0(storage_dir=storage_dir, google_api_key=google_api_key)

    def _init_mem0(self, *, storage_dir: Path | None, google_api_key: str) -> None:
        try:
            from mem0 import Memory

            cfg: dict[str, Any] = {
                "llm": {
                    "provider": "gemini",
                    "config": {
                        "model": "gemini-3.5-flash",
                        "api_key": google_api_key,
                    },
                },
                "embedder": {
                    "provider": "gemini",
                    "config": {
                        "model": "models/gemini-embedding-001",
                        "api_key": google_api_key,
                    },
                },
            }
            if storage_dir is not None:
                cfg["vector_store"] = {
                    "provider": "qdrant",
                    "config": {
                        "collection_name": "wolf_mem0",
                        "path": str(storage_dir / "mem0_qdrant"),
                    },
                }
            self._mem0 = Memory.from_config(cfg)
        except Exception as exc:
            logger.warning("Mem0 live initialization skipped (%s); using local Qdrant memory.", exc)
            self._mem0 = None

    def _ensure_collection(self) -> None:
        if not self._client.collection_exists(self.COLLECTION_NAME):
            self._client.create_collection(
                collection_name=self.COLLECTION_NAME,
                vectors_config=models.VectorParams(
                    size=self.embedder.dim,
                    distance=models.Distance.COSINE,
                ),
            )

    @staticmethod
    def _extract_slot(text: str) -> tuple[str | None, str]:
        for slot, pattern in _FACT_EXTRACTORS:
            match = pattern.search(text)
            if match:
                value = match.group(1).strip()
                return slot, f"{slot}={value}"
        return None, text

    def remember(self, user_id: str, text: str) -> MemoryRecord:
        """Scrub PII, resolve slot contradictions, and persist memory."""
        scrubbed = redact_pii((text or "").strip()).redacted_text
        slot, canonical_fact = self._extract_slot(scrubbed)

        # Deterministic UUID per (user_id, slot) so updating a preference overwrites stale state
        if slot is not None:
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{user_id}:slot:{slot}"))
            stored_text = f"{canonical_fact} ({scrubbed})"
        else:
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{user_id}:note:{scrubbed.lower()}"))
            stored_text = scrubbed

        vec = self.embedder.embed_query(stored_text)
        now = time.time()
        self._client.upsert(
            collection_name=self.COLLECTION_NAME,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector=vec.tolist(),
                    payload={
                        "memory_id": point_id,
                        "user_id": user_id,
                        "slot": slot,
                        "canonical_fact": canonical_fact,
                        "text": stored_text,
                        "updated_at": now,
                    },
                )
            ],
        )

        if self._mem0 is not None:
            try:
                self._mem0.add(scrubbed, user_id=user_id)
            except Exception as exc:
                logger.debug("Mem0 sync add skipped: %s", exc)

        return MemoryRecord(
            memory_id=point_id,
            user_id=user_id,
            slot=slot,
            text=stored_text,
            score=1.0,
            updated_at=now,
        )

    def recall(self, user_id: str, query: str, *, top_k: int = 3) -> list[MemoryRecord]:
        """Retrieve relevant memories for a specific user."""
        cleaned_query = redact_pii((query or "").strip()).redacted_text
        if not cleaned_query:
            return []
        q_vec = self.embedder.embed_query(cleaned_query)
        response = self._client.query_points(
            collection_name=self.COLLECTION_NAME,
            query=q_vec.tolist(),
            query_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="user_id",
                        match=models.MatchValue(value=user_id),
                    )
                ]
            ),
            limit=top_k,
            with_payload=True,
        )
        records: list[MemoryRecord] = []
        for point in response.points:
            payload = point.payload or {}
            records.append(
                MemoryRecord(
                    memory_id=str(payload.get("memory_id", point.id)),
                    user_id=str(payload.get("user_id", user_id)),
                    slot=payload.get("slot"),
                    text=str(payload.get("text", "")),
                    score=round(float(point.score), 4),
                    updated_at=float(payload.get("updated_at", 0.0)),
                )
            )
        return records

    def get_profile(self, user_id: str) -> dict[str, str]:
        """Return latest resolved key-value preference slots for a user."""
        records, _ = self._client.scroll(
            collection_name=self.COLLECTION_NAME,
            scroll_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="user_id",
                        match=models.MatchValue(value=user_id),
                    )
                ]
            ),
            limit=64,
            with_payload=True,
        )
        profile: dict[str, str] = {}
        for point in records:
            payload = point.payload or {}
            slot = payload.get("slot")
            canonical = payload.get("canonical_fact", "")
            if isinstance(slot, str) and "=" in str(canonical):
                profile[slot] = str(canonical).split("=", 1)[1].strip()
        return profile

    def clear(self, user_id: str) -> None:
        """Delete all memories belonging to a user."""
        self._client.delete(
            collection_name=self.COLLECTION_NAME,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="user_id",
                            match=models.MatchValue(value=user_id),
                        )
                    ]
                )
            ),
        )

