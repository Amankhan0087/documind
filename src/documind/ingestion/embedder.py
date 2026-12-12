"""Text embedders.

``SentenceTransformerEmbedder`` gives real semantic vectors. ``HashingEmbedder``
is a dependency-free fallback (feature hashing of words and bigrams): it is
deterministic and fast, but only captures lexical overlap, not meaning.
"""

from __future__ import annotations

import logging
import math
import threading
import zlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence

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
        try:  # use the downloaded copy without asking the Hub for updates
            self._model = SentenceTransformer(model_name, local_files_only=True)
        except Exception:  # not cached yet: download it once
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


class BackgroundEmbedder(Embedder):
    """Builds the real embedder in a background thread.

    Importing ``sentence-transformers`` can take close to a minute, so the UI
    should not wait for it. ``dim``, ``embed`` and ``name`` delegate to the real
    embedder; ``dim`` and ``embed`` block until it is ready.
    """

    def __init__(self, factory: Callable[[], Embedder]) -> None:
        self._inner: Embedder | None = None
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._load, args=(factory,), daemon=True)
        self._thread.start()

    def _load(self, factory: Callable[[], Embedder]) -> None:
        try:
            self._inner = factory()
        except Exception as exc:  # re-raised in the caller's thread
            self._error = exc

    @property
    def ready(self) -> bool:
        return not self._thread.is_alive()

    @property
    def name(self) -> str:  # type: ignore[override]
        return self._inner.name if self._inner else "loading in background..."

    def _wait(self) -> Embedder:
        self._thread.join()
        if self._inner is None:
            raise RuntimeError(f"Embedding model failed to load: {self._error}")
        return self._inner

    @property
    def dim(self) -> int:
        return self._wait().dim

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return self._wait().embed(texts)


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
