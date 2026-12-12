"""Text embedders.

``SentenceTransformerEmbedder`` gives real semantic vectors. ``HashingEmbedder``
is a dependency-free fallback (feature hashing of words and bigrams): it is
deterministic and fast, but only captures lexical overlap, not meaning.
"""

from __future__ import annotations

import logging
import math
import zlib
from abc import ABC, abstractmethod
from collections.abc import Sequence

import numpy as np

from documind.retrieval.tokenizer import tokenize

logger = logging.getLogger(__name__)


class Embedder(ABC):
    """Turns texts into a ``(n, dim)`` float32 matrix."""

    name: str = "embedder"

    @property
    @abstractmethod
    def dim(self) -> int: ...

    @abstractmethod
    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


class HashingEmbedder(Embedder):
    """Signed feature-hashing embedder over unigrams and bigrams."""

    name = "hashing"

    def __init__(self, dim: int = 384) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
            counts: dict[str, int] = {}
            for feature in features:
                counts[feature] = counts.get(feature, 0) + 1
            for feature, count in counts.items():
                raw = zlib.crc32(feature.encode("utf-8"))
                sign = 1.0 if zlib.crc32(b"#" + feature.encode("utf-8")) & 1 else -1.0
                out[row, raw % self._dim] += sign * (1.0 + math.log(count))
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return out / norms


class SentenceTransformerEmbedder(Embedder):
    """Local semantic embeddings via the ``sentence-transformers`` package."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer  # heavy, imported lazily

        self.name = model_name
        self._model = SentenceTransformer(model_name)
        get_dim = getattr(
            self._model,
            "get_embedding_dimension",
            getattr(self._model, "get_sentence_embedding_dimension", None),
        )
        self._dim = int(get_dim())

    @property
    def dim(self) -> int:
        return self._dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self._model.encode(
            list(texts), normalize_embeddings=True, show_progress_bar=False
        )
        return np.asarray(vectors, dtype=np.float32)


def get_embedder(model_name: str, backend: str = "auto") -> Embedder:
    """Create an embedder.

    ``backend`` is ``auto`` (try sentence-transformers, fall back to hashing),
    ``sentence-transformers`` (fail loudly if unavailable) or ``hashing``.
    """
    backend = backend.lower()
    if backend == "hashing":
        return HashingEmbedder()
    if backend not in {"auto", "sentence-transformers"}:
        raise ValueError(f"unknown embedding backend: {backend!r}")
    try:
        return SentenceTransformerEmbedder(model_name)
    except Exception as exc:  # ImportError, model download failure, ...
        if backend == "sentence-transformers":
            raise
        logger.warning("sentence-transformers unavailable (%s); using hashing embedder", exc)
        return HashingEmbedder()
