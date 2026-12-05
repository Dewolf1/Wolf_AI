"""Hardened async-safe tool implementations with validation, timeouts, and PII scrubbing."""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import sys
import time
import urllib.parse
import webbrowser
from pathlib import Path
from typing import Any

from wolf_ai.guardrails.pii import redact_pii

logger = logging.getLogger(__name__)

ALLOWED_MEDIA_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}
_SHELL_METACHARACTERS = set(";&|`$><\n\r")


def validate_http_url(url: str) -> str:
    """Validate and normalize an HTTP/HTTPS URL, rejecting unsafe schemes."""
    raw = (url or "").strip()
    if not raw or any(ch in _SHELL_METACHARACTERS for ch in raw):
        raise ValueError("Invalid URL characters.")
    parsed_raw = urllib.parse.urlparse(raw)
    if parsed_raw.scheme and parsed_raw.scheme not in {"http", "https"}:
        # Handle host:port without scheme (e.g. localhost:8000) vs unsafe schemes (javascript:, file:)
        if not raw.lower().startswith(("localhost:", "127.0.0.1:")):
            raise ValueError(f"Unsupported URL scheme: {parsed_raw.scheme!r}")
    normalized = raw if raw.lower().startswith(("http://", "https://")) else f"https://{raw}"
    parsed = urllib.parse.urlparse(normalized)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        raise ValueError(f"Unsupported or incomplete URL scheme: {parsed.scheme!r}")
    return normalized


def validate_media_path(file_path: str) -> Path:
    """Validate a local audio file path before launching a media player."""
    raw = (file_path or "").strip()
    if not raw or any(ch in _SHELL_METACHARACTERS for ch in raw):
        raise ValueError("Invalid media path.")
    path = Path(raw).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Audio file not found: {file_path}")
    if path.suffix.lower() not in ALLOWED_MEDIA_EXTENSIONS:
        raise ValueError(f"Unsupported audio extension: {path.suffix!r}")
    return path


def open_file_explorer_sync() -> str:
    """Open a new OS file manager window."""
    if sys.platform == "win32":
        subprocess.Popen(["explorer", "/n,", "C:\\"])
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "/"])
    else:
        subprocess.Popen(["xdg-open", "/"])
    logger.info("Opened new File Explorer window.")
    return "Opened a new File Explorer window, Sir."


def open_default_browser_sync() -> str:
    """Open Google in a fresh browser tab."""
    url = f"https://www.google.com/?nocache={time.time()}"
    webbrowser.open(url, new=2)
    logger.info("Opened default web browser to: %s", url)
    return "Opened your default browser to Google, Sir."


def open_website_sync(url: str) -> str:
    """Open a validated HTTP/HTTPS URL in a new browser tab."""
    safe_url = validate_http_url(url)
    webbrowser.open(safe_url, new=2)
    logger.info("Opened website: %s", safe_url)
    return f"Opened {safe_url}, Sir."


def play_music_sync(file_path: str) -> str:
    """Play a validated local audio file."""
    safe_path = validate_media_path(file_path)
    if sys.platform == "win32":
        os.startfile(str(safe_path))  # type: ignore[attr-defined]
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(safe_path)])
    else:
        subprocess.Popen(["xdg-open", str(safe_path)])
    logger.info("Playing music: %s", safe_path)
    return f"Playing {safe_path.name}, Sir."


def play_youtube_music_sync(query: str) -> str:
    """Open YouTube search results for a sanitized music query."""
    cleaned = redact_pii((query or "").strip()).redacted_text
    if not cleaned:
        raise ValueError("Music query cannot be empty.")
    encoded = urllib.parse.quote_plus(cleaned)
    youtube_url = f"https://www.youtube.com/results?search_query={encoded}&nocache={int(time.time())}"
    webbrowser.open(youtube_url, new=2)
    logger.info("Searching YouTube for: %s", cleaned)
    return f"Opened YouTube for '{cleaned}', Sir."


def _ddg_search_sync(query: str) -> str:
    from langchain_community.tools import DuckDuckGoSearchRun

    return DuckDuckGoSearchRun().run(tool_input=query)


def _wiki_summary_sync(query: str) -> str:
    import wikipedia

    return wikipedia.summary(query, sentences=2)


async def safe_get_weather(
    city: str,
    *,
    timeout_s: float = 8.0,
    search_fn: Any | None = None,
) -> str:
    """Fetch current temperature for a city without blocking the asyncio event loop."""
    cleaned_city = redact_pii((city or "").strip()).redacted_text
    if not cleaned_city:
        return "Please provide a city name, Sir."
    fn = search_fn or _ddg_search_sync
    query = f"current temperature in {cleaned_city}"
    try:
        result = await asyncio.wait_for(asyncio.to_thread(fn, query), timeout=timeout_s)
        logger.info("Weather search result for %s: %s", cleaned_city, result)
        return f"{result}, Sir." if result else f"No weather data found for {cleaned_city}, Sir."
    except TimeoutError:
        logger.warning("Weather search timed out for %s after %.1fs", cleaned_city, timeout_s)
        return f"Weather lookup timed out for {cleaned_city}, Sir."
    except Exception as exc:
        logger.error("Error retrieving weather for %s: %s", cleaned_city, exc)
        return "An error occurred while retrieving the weather, Sir."


async def safe_search_web(
    query: str,
    *,
    timeout_s: float = 8.0,
    ddg_fn: Any | None = None,
    wiki_fn: Any | None = None,
) -> str:
    """Run DuckDuckGo search with Wikipedia fallback off the event loop and with PII scrubbed."""
    redacted = redact_pii((query or "").strip())
    safe_query = redacted.redacted_text
    if not safe_query:
        return "Please provide a search query, Sir."

    ddg = ddg_fn or _ddg_search_sync
    wiki = wiki_fn or _wiki_summary_sync
    try:
        result = await asyncio.wait_for(asyncio.to_thread(ddg, safe_query), timeout=timeout_s)
        if result and result.strip():
            logger.info("DuckDuckGo result for '%s'", safe_query)
            return f"{result.strip()}, Sir."

        summary = await asyncio.wait_for(asyncio.to_thread(wiki, safe_query), timeout=timeout_s)
        if summary and summary.strip():
            logger.info("Wikipedia fallback for '%s'", safe_query)
            return f"{summary.strip()}, Sir."
        return "No relevant web results were found, Sir."
    except TimeoutError:
        logger.warning("Web search timed out for '%s' after %.1fs", safe_query, timeout_s)
        return "Web search timed out, Sir."
    except Exception as exc:
        logger.error("Error during search for '%s': %s", safe_query, exc)
        return "An error occurred while retrieving that information, Sir."
