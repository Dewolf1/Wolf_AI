"""Structured JSONL turn logging and failure-slice telemetry for Wolf AI."""

from __future__ import annotations

import json
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path


@dataclass(frozen=True)
class TurnRecord:
    """One recorded assistant turn with latency, routing, retrieval, and guardrail signals."""

    turn_id: str
    timestamp: str
    user_id: str
    redacted_query: str
    normalized_query: str
    pii_detected: tuple[str, ...]
    route_intent: str
    route_confidence: float
    route_backend: str
    tool_executed: str
    cache_hit: bool
    abstained: bool
    grounded: bool
    citations: tuple[str, ...]
    retrieved_chunk_ids: tuple[str, ...]
    top_retrieval_score: float
    route_ms: float
    retrieve_ms: float
    rerank_ms: float
    llm_ms: float
    total_ms: float
    error: str | None = None
    answer_preview: str = ""


class TurnLogger:
    """Append-only JSONL turn logger."""

    def __init__(self, log_path: Path) -> None:
        self.log_path = log_path

    def log(self, record: TurnRecord) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

    def read_all(self) -> list[dict]:
        if not self.log_path.is_file():
            return []
        rows: list[dict] = []
        for line in self.log_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        return rows

    @staticmethod
    def new_turn_id() -> str:
        return uuid.uuid4().hex[:12]

    @staticmethod
    def now_iso() -> str:
        return datetime.now(UTC).isoformat()
