"""Tests for dual LiveKit voice agent modes (realtime and modular pipeline)."""

from __future__ import annotations

import asyncio
from unittest.mock import MagicMock

import agent as agent_module
import pytest
from wolf_ai.config import Settings


async def _build_async(settings: Settings):
    return agent_module.build_agent_and_session(settings)


def test_build_agent_realtime_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        agent_module.google.beta.realtime,
        "RealtimeModel",
        lambda **kwargs: MagicMock(name="RealtimeModel", kwargs=kwargs),
    )
    settings = Settings(voice_mode="realtime", persona_mode="fintech", google_api_key="test-key")
    assistant, session = asyncio.run(_build_async(settings))
    assert assistant is not None
    assert session is not None
    assert len(assistant.tools) == 8


def test_build_agent_pipeline_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent_module.silero.VAD, "load", lambda **kwargs: MagicMock(name="SileroVAD"))
    monkeypatch.setattr(agent_module.google, "LLM", lambda **kwargs: MagicMock(name="GeminiLLM"))
    monkeypatch.setattr(agent_module.google, "STT", lambda **kwargs: MagicMock(name="GoogleSTT"))
    monkeypatch.setattr(agent_module.google, "TTS", lambda **kwargs: MagicMock(name="GoogleTTS"))

    settings = Settings(voice_mode="pipeline", persona_mode="butler", google_api_key="test-key")
    assistant, session = asyncio.run(_build_async(settings))
    assert assistant is not None
    assert session is not None
    assert len(assistant.tools) == 8
