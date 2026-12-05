"""Dense embedding backends (deterministic local subword hashing + cached Gemini)."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from typing import Protocol

import numpy as np

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"\*99#|[a-z0-9]+\+1|[a-z0-9]+")


class EmbeddingBackend(Protocol):
    """Protocol for text embedding providers."""

    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        """Return an (N, dim) L2-normalized float32 matrix."""
        ...

    def embed_query(self, text: str) -> np.ndarray:
        """Return a (dim,) L2-normalized float32 vector."""
        ...


class LocalHybridEmbedder:
    """Fast, zero-network subword+word signed feature-hashing embedder."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def _encode_one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        lowered = (text or "").lower()
        tokens = _TOKEN_RE.findall(lowered)

        # Unigrams + word bigrams + character 3-5 grams for typo/ASR tolerance
        features: list[tuple[str, float]] = []
        for tok in tokens:
            features.append((f"w:{tok}", 2.0))
            padded = f"<{tok}>"
            if len(padded) >= 3:
                for i in range(len(padded) - 2):
                    features.append((f"c3:{padded[i:i + 3]}", 0.6))
        for i in range(len(tokens) - 1):
            features.append((f"b:{tokens[i]}_{tokens[i + 1]}", 1.5))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.vstack([self._encode_one(t) for t in texts]).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode_one(text)


class GeminiEmbedder:
    """Gemini embedding backend with local JSON disk cache and offline fallback."""

    def __init__(
        self,
        *,
        model: str = "gemini-embedding-001",
        api_key: str = "",
        cache_path: Path | None = None,
        fallback_dim: int = 384,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.cache_path = cache_path
        self._fallback = LocalHybridEmbedder(dim=fallback_dim)
        self._cache: dict[str, list[float]] = {}
        self.dim = fallback_dim
        self._load_cache()

    def _cache_key(self, text: str) -> str:
        raw = f"{self.model}:{text}".encode()
        return hashlib.sha256(raw).hexdigest()

    def _load_cache(self) -> None:
        if self.cache_path and self.cache_path.is_file():
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._cache = data
                    for val in self._cache.values():
                        if isinstance(val, list) and val:
                            self.dim = len(val)
                            break
            except (OSError, json.JSONDecodeError):
                self._cache = {}

    def _save_cache(self) -> None:
        if not self.cache_path:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")

    @staticmethod
    def _normalize(values: list[float]) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float32)
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr /= norm
        return arr

    def _call_api(self, texts: list[str]) -> list[list[float]]:
        from google import genai

        client = genai.Client(api_key=self.api_key) if self.api_key else genai.Client()
        response = client.models.embed_content(model=self.model, contents=texts)
        embeddings = getattr(response, "embeddings", None) or []
        return [list(item.values) for item in embeddings]

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)

        missing_indices: list[int] = []
        missing_texts: list[str] = []
        keys = [self._cache_key(t) for t in texts]
        for idx, key in enumerate(keys):
            if key not in self._cache:
                missing_indices.append(idx)
                missing_texts.append(texts[idx])

        if missing_texts:
            try:
                vectors = self._call_api(missing_texts)
                if len(vectors) == len(missing_texts):
                    for idx, vec in zip(missing_indices, vectors, strict=True):
                        self._cache[keys[idx]] = vec
                        self.dim = len(vec)
                    self._save_cache()
            except Exception as exc:
                logger.warning("Gemini embed_documents failed (%s); using local embedder.", exc)
                return self._fallback.embed_documents(texts)

        if all(k in self._cache for k in keys):
            return np.vstack([self._normalize(self._cache[k]) for k in keys]).astype(np.float32)
        return self._fallback.embed_documents(texts)

    def embed_query(self, text: str) -> np.ndarray:
        key = self._cache_key(text)
        if key in self._cache:
            return self._normalize(self._cache[key])
        try:
            vectors = self._call_api([text])
            if vectors:
                self._cache[key] = vectors[0]
                self.dim = len(vectors[0])
                self._save_cache()
                return self._normalize(vectors[0])
        except Exception as exc:
            logger.warning("Gemini embed_query failed (%s); using local embedder.", exc)
        return self._fallback.embed_query(text)
