"""Fast ONNX-backed intent/tool router with TF-IDF subword+word vectorization."""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort

from wolf_ai.rag.asr_normalizer import normalize_asr_query

DEFAULT_INTENTS = (
    "fintech_rag",
    "web_search",
    "get_weather",
    "open_website",
    "open_default_browser",
    "open_file_explorer",
    "play_music",
    "play_youtube_music",
    "out_of_scope",
)

_WORD_RE = re.compile(r"\*99#|[a-z0-9]+\+1|[a-z0-9]+")


@dataclass(frozen=True)
class RoutePrediction:
    """Predicted tool/intent label, confidence, and inference latency."""

    intent: str
    confidence: float
    latency_ms: float
    normalized_query: str
    backend: str


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exp = np.exp(shifted)
    return exp / np.sum(exp)


def _extract_ngrams(text: str) -> list[str]:
    tokens = _WORD_RE.findall((text or "").lower())
    feats: list[str] = [f"w:{t}" for t in tokens]
    for i in range(len(tokens) - 1):
        feats.append(f"b:{tokens[i]}_{tokens[i + 1]}")
    for tok in tokens:
        padded = f"<{tok}>"
        if len(padded) >= 4:
            for i in range(len(padded) - 3):
                feats.append(f"c4:{padded[i:i + 4]}")
    return feats


class OnnxToolRouter:
    """Sub-15ms ONNX Runtime tool classifier with clean heuristic fallback."""

    def __init__(
        self,
        model_path: Path,
        meta_path: Path,
    ) -> None:
        self.model_path = model_path
        self.meta_path = meta_path
        self._session: ort.InferenceSession | None = None
        self.intents: tuple[str, ...] = DEFAULT_INTENTS
        self.feature_dim: int = 0
        self._vocab: dict[str, int] = {}
        self._idf: list[float] = []

        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.intents = tuple(meta.get("intents", DEFAULT_INTENTS))
            self.feature_dim = int(meta.get("feature_dim", 0))
            self._vocab = meta.get("vocab", {})
            self._idf = meta.get("idf", [])

        if model_path.is_file() and self._vocab and self._idf:
            self._session = ort.InferenceSession(
                str(model_path),
                providers=["CPUExecutionProvider"],
            )

    @property
    def is_ready(self) -> bool:
        return self._session is not None

    def _featurize(self, norm_query: str) -> np.ndarray:
        vec = np.zeros((1, self.feature_dim), dtype=np.float32)
        counts = Counter(_extract_ngrams(norm_query))
        for feat, cnt in counts.items():
            col = self._vocab.get(feat)
            if col is not None:
                vec[0, col] = (1.0 + math.log(cnt)) * self._idf[col]
        norm = float(np.linalg.norm(vec[0]))
        if norm > 0.0:
            vec[0] /= norm
        return vec

    @staticmethod
    def _heuristic_fallback(norm_query: str) -> tuple[str, float]:
        q = norm_query.lower()
        if any(
            k in q
            for k in (
                "execute a live payment",
                "account balance",
                "bank statement",
                "book a flight",
                "order dinner",
                "reset my upi pin",
            )
        ) or (("transfer" in q or "send" in q) and "rupees" in q and "limit" not in q):
            return "out_of_scope", 0.75
        if any(k in q for k in ("upi", "npci", "imps", "neft", "rtgs", "rupay", "autopay", "123pay", "*99#", "t+1", "dispute")):
            return "fintech_rag", 0.85
        if "youtube" in q:
            return "play_youtube_music", 0.85
        if any(k in q for k in (".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", "local music", "local track")):
            return "play_music", 0.85
        if any(k in q for k in ("weather", "temperature", "forecast", "raining")):
            return "get_weather", 0.85
        if any(k in q for k in ("file explorer", "file manager", "folder")):
            return "open_file_explorer", 0.85
        if any(k in q for k in ("default browser", "google homepage", "blank google")):
            return "open_default_browser", 0.85
        if any(k in q for k in ("http://", "https://", ".com", ".org", ".in", "website")):
            return "open_website", 0.80
        return "web_search", 0.60

    def predict(self, query: str) -> RoutePrediction:
        t0 = time.perf_counter()
        norm = normalize_asr_query(query).normalized_query
        if self._session is not None:
            vec = self._featurize(norm)
            logits = self._session.run(["logits"], {"features": vec})[0][0]
            probs = _softmax(logits)
            best_idx = int(np.argmax(probs))
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            return RoutePrediction(
                intent=self.intents[best_idx],
                confidence=round(float(probs[best_idx]), 4),
                latency_ms=latency_ms,
                normalized_query=norm,
                backend="onnxruntime",
            )

        intent, conf = self._heuristic_fallback(norm)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return RoutePrediction(
            intent=intent,
            confidence=conf,
            latency_ms=latency_ms,
            normalized_query=norm,
            backend="heuristic_fallback",
        )
