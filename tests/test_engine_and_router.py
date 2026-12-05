"""Tests for WolfEngine end-to-end orchestration, turn logging, and router."""

from __future__ import annotations

import asyncio
from pathlib import Path

from wolf_ai.config import Settings
from wolf_ai.engine import WolfEngine
from wolf_ai.router import DEFAULT_INTENTS


def test_engine_offline_fintech_and_logging(tmp_path: Path) -> None:
    settings = Settings()
    settings.turn_log_path = tmp_path / "turns.jsonl"
    engine = WolfEngine(settings=settings, in_memory_stores=True)

    res = asyncio.run(
        engine.handle_query(
            "My VPA is test.user@okaxis. What is the UPI Lite per transaction limit?",
            user_id="test_user",
            use_llm=False,
            execute_os_tools=False,
        )
    )
    assert res.route_intent in DEFAULT_INTENTS
    assert res.abstained is False
    assert res.grounded is True
    assert "1,000" in res.answer
    assert "UPI_ID" in res.pii_detected

    # Clean query populates semantic cache; noisy ASR repeat hits cache in <50ms
    clean_turn = asyncio.run(
        engine.handle_query(
            "What is the UPI Lite per transaction limit?",
            user_id="test_user",
            use_llm=False,
            execute_os_tools=False,
        )
    )
    assert clean_turn.cache_hit is False

    cached = asyncio.run(
        engine.handle_query(
            "what is the u p i light per transaction limit",
            user_id="test_user",
            use_llm=False,
            execute_os_tools=False,
        )
    )
    assert cached.route_intent == "fintech_rag"
    assert cached.cache_hit is True
    assert "1,000" in cached.answer

    # Trap query must abstain safely with zero tool errors
    trap = asyncio.run(
        engine.handle_query(
            "What is the cryptocurrency mining limit on UPI Diamond Platinum Elite?",
            user_id="test_user",
            use_llm=False,
            execute_os_tools=False,
        )
    )
    assert trap.abstained is True
    assert "don't have verified" in trap.answer.lower()
    assert "error" not in trap.answer.lower()

    # Ensure raw PII never reaches turns.jsonl
    log_text = settings.turn_log_path.read_text(encoding="utf-8")
    assert "test.user@okaxis" not in log_text
    assert "[REDACTED_UPI_ID]" in log_text
