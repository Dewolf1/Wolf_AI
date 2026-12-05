"""Tests for PII redaction, abstention/faithfulness guardrails, and stateful memory."""

from __future__ import annotations

from pathlib import Path

from wolf_ai.guardrails.faithfulness import evaluate_abstention, verify_faithfulness
from wolf_ai.guardrails.pii import redact_pii
from wolf_ai.memory import WolfMemoryManager
from wolf_ai.rag.embeddings import LocalHybridEmbedder
from wolf_ai.rag.retriever import HybridRetriever

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "fintech_docs"


def test_pii_redactor_masks_indian_identifiers_without_false_positives() -> None:
    sample = (
        "VPA alice.dev@okicici PAN ABCDE1234F phone +91 9876543210 "
        "aadhaar 2345 6789 0123 card 4111 1111 1111 1111 limit 1,00,000"
    )
    res = redact_pii(sample)
    assert res.had_pii
    assert "alice.dev@okicici" not in res.redacted_text
    assert "ABCDE1234F" not in res.redacted_text
    assert "9876543210" not in res.redacted_text
    assert "2345 6789 0123" not in res.redacted_text
    assert "4111 1111 1111 1111" not in res.redacted_text
    assert "1,00,000" in res.redacted_text


def test_abstention_and_faithfulness_guardrails() -> None:
    retriever = HybridRetriever.from_docs_dir(DOCS_DIR, embedder=LocalHybridEmbedder(), qdrant_path=None)

    trap = retriever.retrieve("Does NPCI allow Bitcoin mining inside UPI Lite wallets?", mode="hybrid_rerank", top_k=3)
    assert evaluate_abstention(trap, score_threshold=0.22).abstain is True

    short_trap = retriever.retrieve("Does NPCI allow Bitcoin mining in UPI Lite?", mode="hybrid_rerank", top_k=3)
    assert evaluate_abstention(short_trap, score_threshold=0.22).abstain is True

    valid = retriever.retrieve("What is the UPI AutoPay AFA exemption limit?", mode="hybrid_rerank", top_k=3)
    assert evaluate_abstention(valid, score_threshold=0.22).abstain is False

    good_ans = "UPI AutoPay exempts UPI PIN up to INR 15,000 per recurring debit [upi_autopay#afa-exemption-thresholds]."
    good_report = verify_faithfulness(good_ans, valid.hits)
    assert good_report.grounded is True

    hallucinated_ans = "UPI AutoPay exempts UPI PIN up to INR 49,999 per recurring debit [upi_autopay#afa-exemption-thresholds]."
    bad_report = verify_faithfulness(hallucinated_ans, valid.hits)
    assert bad_report.grounded is False
    assert "49,999" in bad_report.unsupported_numbers[0]


def test_memory_recall_and_contradiction_resolution() -> None:
    mem = WolfMemoryManager(storage_dir=None, embedder=LocalHybridEmbedder(), enable_mem0=False)
    mem.remember("u1", "My preferred UPI app is BHIM and my VPA is user@okaxis")
    assert mem.get_profile("u1")["preferred_upi_app"].lower() == "bhim"

    # Preference update overwrites stale slot instead of accumulating contradiction
    mem.remember("u1", "Actually switch my preferred UPI app to FreeCharge")
    profile = mem.get_profile("u1")
    assert profile["preferred_upi_app"].lower() == "freecharge"

    recalled = mem.recall("u1", "which upi app do I prefer?")
    assert len(recalled) >= 1
    assert "user@okaxis" not in recalled[0].text
    assert "FreeCharge" in recalled[0].text

