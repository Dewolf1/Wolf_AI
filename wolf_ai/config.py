"""Central configuration for Wolf AI runtime, RAG, guardrails, and evaluation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Settings:
    """Runtime settings loaded from environment variables with safe defaults."""

    persona_mode: str = field(default_factory=lambda: os.getenv("WOLF_PERSONA_MODE", "fintech"))
    voice_mode: str = field(default_factory=lambda: os.getenv("WOLF_VOICE_MODE", "realtime"))
    llm_model: str = field(default_factory=lambda: os.getenv("WOLF_LLM_MODEL", "gemini-3.5-flash-lite"))
    embedding_model: str = field(
        default_factory=lambda: os.getenv("WOLF_EMBEDDING_MODEL", "gemini-embedding-001")
    )
    google_api_key: str = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""))

    docs_dir: Path = PROJECT_ROOT / "data" / "fintech_docs"
    vector_store_dir: Path = PROJECT_ROOT / "data" / "vector_store"
    router_model_path: Path = PROJECT_ROOT / "models" / "tool_router.onnx"
    router_meta_path: Path = PROJECT_ROOT / "models" / "tool_router_meta.json"
    turn_log_path: Path = PROJECT_ROOT / "logs" / "turns.jsonl"
    memory_db_dir: Path = PROJECT_ROOT / "data" / "memory_store"

    # Retrieval & guardrail thresholds
    chunk_size_chars: int = 700
    chunk_overlap_chars: int = 120
    top_k_dense: int = 8
    top_k_bm25: int = 8
    top_k_final: int = 3
    abstention_score_threshold: float = 0.22
    semantic_cache_threshold: float = 0.92
    tool_timeout_seconds: float = 8.0


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment."""
    return Settings()

