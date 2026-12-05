"""PII detection and redaction for Indian fintech & personal identifiers."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Ordered from most specific structured identifiers to broader numeric patterns
_PII_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "PAN",
        re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b"),
        "[REDACTED_PAN]",
    ),
    (
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    (
        "UPI_ID",
        re.compile(r"\b[a-zA-Z0-9._-]{2,}@(?!example\b)[a-zA-Z]{2,20}\b"),
        "[REDACTED_UPI_ID]",
    ),
    (
        "CARD_NUMBER",
        re.compile(r"\b(?:\d[ -]?){13,19}\b"),
        "[REDACTED_CARD]",
    ),
    (
        "AADHAAR",
        re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b"),
        "[REDACTED_AADHAAR]",
    ),
    (
        "IN_PHONE",
        re.compile(r"(?<!\d)(?:\+91[- ]?|0)?[6-9]\d{9}(?!\d)"),
        "[REDACTED_PHONE]",
    ),
)


@dataclass(frozen=True)
class RedactionResult:
    """Result of PII scanning and masking."""

    redacted_text: str
    found_types: tuple[str, ...]

    @property
    def had_pii(self) -> bool:
        return bool(self.found_types)


def _passes_luhn(digits: str) -> bool:
    """Validate potential payment card numbers via Luhn checksum to minimize false positives."""
    if not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


def redact_pii(text: str) -> RedactionResult:
    """Mask sensitive Indian financial/personal PII before logging or external web calls."""
    if not text:
        return RedactionResult(redacted_text="", found_types=())

    cleaned = text
    detected: list[str] = []

    for label, pattern, replacement in _PII_PATTERNS:
        if label == "CARD_NUMBER":
            def _card_sub(match: re.Match[str], lbl: str = label, rep: str = replacement) -> str:
                raw = match.group(0)
                digits = re.sub(r"\D", "", raw)
                if len(digits) == 12 and digits[0] in "23456789":
                    return raw  # defer 12-digit numbers to Aadhaar check
                if _passes_luhn(digits):
                    if lbl not in detected:
                        detected.append(lbl)
                    return rep
                return raw

            cleaned = pattern.sub(_card_sub, cleaned)
            continue

        matches = pattern.findall(cleaned)
        if matches:
            detected.append(label)
            cleaned = pattern.sub(replacement, cleaned)

    return RedactionResult(redacted_text=cleaned, found_types=tuple(detected))

