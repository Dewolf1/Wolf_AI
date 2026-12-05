"""Phonetic and acronym normalization for voice-transcribed Indian fintech queries."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Ordered normalization patterns mapping common ASR corruptions to canonical fintech terms.
_ASR_REPLACEMENTS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    ("upi_lite", re.compile(r"\b(?:u\.?\s*p\.?\s*i\.?|you\s+pee\s+i)\s+(?:light|lite)\b", re.I), "UPI Lite"),
    ("upi_light_joined", re.compile(r"\bupilight\b", re.I), "UPI Lite"),
    ("upi_autopay", re.compile(r"\b(?:u\.?\s*p\.?\s*i\.?|upi)\s+auto[\s-]+pay\b", re.I), "UPI AutoPay"),
    ("autopay_standalone", re.compile(r"\bauto[\s-]+pay\b", re.I), "AutoPay"),
    ("afa_spaced", re.compile(r"\ba\.?\s*f\.?\s*a\.?\b", re.I), "AFA"),
    ("upi_123pay", re.compile(r"\b(?:u\.?\s*p\.?\s*i\.?|upi)\s+(?:1\s*2\s*3|one\s+two\s+three)\s*pay\b", re.I), "UPI 123PAY"),
    ("upi_spaced", re.compile(r"\bu\.?\s*p\.?\s*i\.?\b", re.I), "UPI"),
    ("npci_spaced", re.compile(r"\b(?:n\.?\s*p\.?\s*c\.?\s*i\.?|npc\s*i|and\s*pci)\b", re.I), "NPCI"),
    ("vpa_asr", re.compile(r"\b(?:v\.?\s*p\.?\s*a\.?|b\.?\s*p\.?\s*a\.?)\b", re.I), "VPA"),
    ("imps_asr", re.compile(r"\bi\.?\s*m\.?\s*p\.?\s*s\.?\b", re.I), "IMPS"),
    ("neft_asr", re.compile(r"\bn\.?\s*e\.?\s*f\.?\s*t\.?\b", re.I), "NEFT"),
    ("rtgs_asr", re.compile(r"\br\.?\s*t\.?\s*g\.?\s*s\.?\b", re.I), "RTGS"),
    ("rbi_asr", re.compile(r"\br\.?\s*b\.?\s*i\.?\b", re.I), "RBI"),
    ("ifsc_asr", re.compile(r"\bi\.?\s*f\.?\s*s\.?\s*c\.?\b", re.I), "IFSC"),
    ("udir_asr", re.compile(r"\bu\.?\s*d\.?\s*i\.?\s*r\.?\b", re.I), "UDIR"),
    ("rupay_asr", re.compile(r"\b(?:ru[\s-]*pay|roo\s*pay|row\s*pay)\b", re.I), "RuPay"),
    ("t_plus_one", re.compile(r"\bt\s+(?:plus|\+)\s+(?:1|one)\b", re.I), "T+1"),
    ("tat_asr", re.compile(r"\bt\.?\s*a\.?\s*t\.?\b", re.I), "TAT"),
    ("ussd_99", re.compile(r"\b(?:star|asterisk)\s*99\s*(?:hash|pound)\b", re.I), "*99#"),
    ("pin_asr", re.compile(r"\bupi\s+pen\b", re.I), "UPI PIN"),
)


@dataclass(frozen=True)
class NormalizationResult:
    """Normalized query text and names of ASR correction rules triggered."""

    original_query: str
    normalized_query: str
    applied_rules: tuple[str, ...]


def normalize_asr_query(query: str) -> NormalizationResult:
    """Normalize noisy ASR transcripts for Indian payments terminology."""
    raw = (query or "").strip()
    if not raw:
        return NormalizationResult(original_query="", normalized_query="", applied_rules=())

    updated = raw
    applied: list[str] = []
    for name, pattern, replacement in _ASR_REPLACEMENTS:
        new_text = pattern.sub(replacement, updated)
        if new_text != updated:
            applied.append(name)
            updated = new_text

    # Collapse extra spaces cleanly while preserving symbols like *99# and T+1
    updated = re.sub(r"\s+", " ", updated).strip()
    return NormalizationResult(
        original_query=raw,
        normalized_query=updated,
        applied_rules=tuple(applied),
    )
