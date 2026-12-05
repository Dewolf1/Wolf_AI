"""Groundedness, numeric claim verification, and calibrated abstention for Fintech RAG."""

from __future__ import annotations

import re
from dataclasses import dataclass

from wolf_ai.rag.retriever import RetrievalResult, ScoredChunk, tokenize_fintech

ABSTENTION_MESSAGE = (
    "I don't have verified NPCI or RBI documentation for that question in my knowledge base."
)

_CITATION_RE = re.compile(r"\[[a-z0-9_]+#[a-z0-9-]+\]", re.I)
_NUMBER_RE = re.compile(r"(?:₹|inr\s*)?\b\d[\d,]*(?:\.\d+)?\b|\bt\+\d+\b|\*\d+#", re.I)
_STOPWORDS = {
    "a", "about", "according", "an", "and", "are", "as", "at", "be", "by", "can",
    "check", "do", "does", "explain", "for", "from", "happens", "has", "have",
    "how", "i", "if", "in", "is", "it", "its", "limit", "many", "may", "me",
    "much", "must", "my", "not", "of", "on", "or", "per", "please", "tell",
    "that", "the", "their", "there", "this", "to", "under", "up", "use", "used",
    "was", "what", "when", "where", "which", "who", "why", "with", "you", "your",
    # Redacted PII placeholder tokens
    "redacted", "upi", "id", "phone", "pan", "aadhaar", "card", "email",
}


@dataclass(frozen=True)
class AbstentionDecision:
    """Decision on whether retrieval evidence is strong enough to answer."""

    abstain: bool
    reason: str
    confidence: float


@dataclass(frozen=True)
class FaithfulnessReport:
    """Post-generation verification of citations and numeric/lexical grounding."""

    grounded: bool
    citation_present: bool
    numeric_verified: bool
    unsupported_numbers: tuple[str, ...]
    entailment_score: float


def _normalize_numeric_token(token: str) -> str:
    cleaned = re.sub(r"(?i)inr\s*|₹|,", "", token.strip()).lower()
    return cleaned


def _content_words(text: str) -> set[str]:
    return {
        tok
        for tok in tokenize_fintech(text)
        if tok not in _STOPWORDS and len(tok) > 1
    }


def evaluate_abstention(
    retrieval: RetrievalResult,
    *,
    score_threshold: float = 0.22,
) -> AbstentionDecision:
    """Abstain when retrieved evidence is weak or fails to cover query domain entities."""
    if not retrieval.hits:
        return AbstentionDecision(
            abstain=True,
            reason="no_chunks_retrieved",
            confidence=0.0,
        )

    top_hit = retrieval.hits[0]
    q_words = _content_words(retrieval.normalized_query)
    top3_words: set[str] = set()
    for hit in retrieval.hits[:3]:
        top3_words |= _content_words(hit.chunk.indexed_text)

    missing_words = q_words - top3_words
    missing_ratio = (len(missing_words) / len(q_words)) if q_words else 1.0

    # Abstain when retrieval floor fails, borderline score has OOV mismatch, or >=50% (>=3) query concepts are ungrounded
    if (
        top_hit.score < score_threshold
        or (top_hit.score < 0.35 and missing_ratio >= 0.42)
        or (missing_ratio >= 0.50 and len(missing_words) >= 3)
    ):
        return AbstentionDecision(
            abstain=True,
            reason=f"low_evidence(score={top_hit.score:.3f},oov_ratio={missing_ratio:.2f})",
            confidence=round(top_hit.score, 4),
        )

    return AbstentionDecision(
        abstain=False,
        reason="sufficient_evidence",
        confidence=round(top_hit.score, 4),
    )


def verify_faithfulness(
    answer: str,
    hits: tuple[ScoredChunk, ...] | list[ScoredChunk],
    *,
    require_citation: bool = True,
    min_entailment: float = 0.35,
) -> FaithfulnessReport:
    """Verify that an answer cites sources and contains no hallucinated numbers/claims."""
    text = (answer or "").strip()
    if not text:
        return FaithfulnessReport(
            grounded=False,
            citation_present=False,
            numeric_verified=False,
            unsupported_numbers=(),
            entailment_score=0.0,
        )

    # Abstention itself is always safe/grounded if no claims are fabricated
    if "don't have verified" in text.lower() or "do not have verified" in text.lower():
        return FaithfulnessReport(
            grounded=True,
            citation_present=False,
            numeric_verified=True,
            unsupported_numbers=(),
            entailment_score=1.0,
        )

    context_text = " ".join(hit.chunk.indexed_text for hit in hits)
    citation_present = bool(_CITATION_RE.search(text))

    context_nums = {_normalize_numeric_token(m.group(0)) for m in _NUMBER_RE.finditer(context_text)}
    answer_nums_raw = [m.group(0) for m in _NUMBER_RE.finditer(text)]
    # Ignore citation bracket suffixes or ordinal bullet digits ("1.", "2.")
    unsupported: list[str] = []
    for raw in answer_nums_raw:
        norm = _normalize_numeric_token(raw)
        if not norm or norm in {"1", "2", "3"}:
            continue
        if norm not in context_nums:
            unsupported.append(raw.strip())

    # Strip citations before computing lexical overlap against context
    answer_without_cites = _CITATION_RE.sub("", text)
    ans_words = _content_words(answer_without_cites)
    ctx_words = _content_words(context_text)
    entailment = (len(ans_words & ctx_words) / len(ans_words)) if ans_words else 0.0

    numeric_verified = len(unsupported) == 0
    grounded = (
        numeric_verified
        and entailment >= min_entailment
        and (citation_present or not require_citation)
    )
    return FaithfulnessReport(
        grounded=grounded,
        citation_present=citation_present,
        numeric_verified=numeric_verified,
        unsupported_numbers=tuple(dict.fromkeys(unsupported)),
        entailment_score=round(entailment, 4),
    )
