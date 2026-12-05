"""Tests for Wolf AI prompts, URL/path validation, and async-safe tools."""

from __future__ import annotations

import asyncio
import time
from pathlib import Path

import pytest
from wolf_ai.prompts import get_system_instruction
from wolf_ai.tools_core import (
    play_youtube_music_sync,
    safe_get_weather,
    safe_search_web,
    validate_http_url,
    validate_media_path,
)


def test_prompts_modes() -> None:
    fintech = get_system_instruction("fintech")
    butler = get_system_instruction("butler")
    assert "NPCI" in fintech and "citations" in fintech.lower()
    assert "Sir" in butler
    assert "Friday" not in fintech and "Friday" not in butler


def test_validate_http_url() -> None:
    assert validate_http_url("npci.org.in") == "https://npci.org.in"
    assert validate_http_url("https://rbi.org.in/scripts") == "https://rbi.org.in/scripts"
    for bad in ("javascript:alert(1)", "file:///etc/passwd", "https://x.com;rm -rf /", ""):
        with pytest.raises(ValueError):
            validate_http_url(bad)


def test_validate_media_path(tmp_path: Path) -> None:
    audio = tmp_path / "track.mp3"
    audio.write_bytes(b"ID3")
    assert validate_media_path(str(audio)) == audio.resolve()

    bad_ext = tmp_path / "evil.sh"
    bad_ext.write_text("echo hi", encoding="utf-8")
    with pytest.raises(ValueError):
        validate_media_path(str(bad_ext))
    with pytest.raises(FileNotFoundError):
        validate_media_path(str(tmp_path / "missing.mp3"))


def test_youtube_url_encoding(monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []
    monkeypatch.setattr("webbrowser.open", lambda url, new=2: opened.append(url) or True)
    msg = play_youtube_music_sync("lofi & chill beats")
    assert "Opened YouTube" in msg
    assert len(opened) == 1
    assert "lofi+%26+chill+beats" in opened[0]


def test_safe_search_web_scrubs_pii_and_falls_back_to_wiki() -> None:
    seen_queries: list[str] = []

    def fake_ddg(q: str) -> str:
        seen_queries.append(q)
        return ""

    def fake_wiki(q: str) -> str:
        seen_queries.append(q)
        return "NPCI operates UPI in India."

    out = asyncio.run(
        safe_search_web(
            "explain NPCI for rohan@okaxis",
            ddg_fn=fake_ddg,
            wiki_fn=fake_wiki,
        )
    )
    assert "NPCI operates UPI" in out
    assert all("rohan@okaxis" not in q for q in seen_queries)
    assert all("[REDACTED_UPI_ID]" in q for q in seen_queries)


def test_safe_get_weather_timeout() -> None:
    def slow_search(_: str) -> str:
        time.sleep(0.3)
        return "25C"

    out = asyncio.run(safe_get_weather("Mumbai", timeout_s=0.05, search_fn=slow_search))
    assert "timed out" in out.lower()
