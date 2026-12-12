"""Public retrieval interface: BM25 + vector search + RRF, fronted by an LRU cache."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from documind.models import Chunk, SearchResult
from documind.retrieval.bm25 import BM25
from documind.retrieval.hybrid import reciprocal_rank_fusion
from documind.retrieval.inverted_index import InvertedIndex
from documind.retrieval.lru_cache import LRUCache
from documind.retrieval.tokenizer import tokenize
from documind.retrieval.vector_store import VectorStore

if TYPE_CHECKING:  # avoid an import cycle with documind.ingestion.embedder
    from documind.ingestion.embedder import Embedder

Mode = Literal["bm25", "vector", "hybrid"]
_CANDIDATE_FACTOR = 4
_MIN_CANDIDATES = 20


@dataclass(frozen=True)
class SearchOutcome:
    """Results of one search plus bookkeeping for the UI."""

    results: list[SearchResult]
    cache_hit: bool
    latency_ms: float


class RetrievalEngine:
    """Indexes chunks and answers queries; caches repeated queries."""

    def __init__(self, embedder: Embedder, cache_capacity: int = 128) -> None:
        self.embedder = embedder
        self._index = InvertedIndex()
        self._bm25 = BM25(self._index)
        self._vectors: VectorStore | None = None  # created on first add
        self._chunks: dict[int, Chunk] = {}
        self._doc_hashes: dict[str, str] = {}
        self._next_id = 0
        self._cache: LRUCache[tuple[str, int, str], list[SearchResult]] = LRUCache(cache_capacity)

    # ---- indexing -------------------------------------------------------

    def has_document(self, content_hash: str) -> bool:
        return content_hash in self._doc_hashes

    def add_chunks(
        self,
        doc_name: str,
        items: list[tuple[int, str]],
        content_hash: str | None = None,
    ) -> int:
        """Index ``(page, text)`` items for ``doc_name``; returns how many were added."""
        if not items:
            return 0
        if content_hash is not None and content_hash in self._doc_hashes:
            return 0
        new_chunks = []
        for page, text in items:
            new_chunks.append(Chunk(self._next_id, doc_name, page, text))
            self._next_id += 1
        vectors = self.embedder.embed([c.text for c in new_chunks])
        if self._vectors is None:
            self._vectors = VectorStore(vectors.shape[1])
        self._vectors.add([c.id for c in new_chunks], vectors)
        for chunk in new_chunks:
            self._chunks[chunk.id] = chunk
            self._index.add_document(chunk.id, tokenize(chunk.text))
        if content_hash is not None:
            self._doc_hashes[content_hash] = doc_name
        self._cache.clear()  # cached results may now be stale
        return len(new_chunks)

    def clear(self) -> None:
        self._index.clear()
        self._vectors = None
        self._chunks.clear()
        self._doc_hashes.clear()
        self._cache.clear()

    # ---- inspection -----------------------------------------------------

    def __len__(self) -> int:
        return len(self._chunks)

    def documents(self) -> dict[str, int]:
        """Map each indexed document name to its number of chunks."""
        counts: dict[str, int] = {}
        for chunk in self._chunks.values():
            counts[chunk.doc_name] = counts.get(chunk.doc_name, 0) + 1
        return counts

    def chunks_for_document(self, doc_name: str) -> list[Chunk]:
        """All chunks of a document (case-insensitive name), in indexing order."""
        wanted = doc_name.strip().lower()
        return [c for c in self._chunks.values() if c.doc_name.lower() == wanted]

    @property
    def cache(self) -> LRUCache[tuple[str, int, str], list[SearchResult]]:
        return self._cache

    # ---- search ---------------------------------------------------------

    def search(self, query: str, k: int = 5, mode: Mode = "hybrid") -> SearchOutcome:
        """Return the top ``k`` chunks for ``query``."""
        start = time.perf_counter()
        normalised = " ".join(query.lower().split())
        key = (normalised, k, mode)
        cached = self._cache.get(key)
        if cached is not None:
            return SearchOutcome(list(cached), True, (time.perf_counter() - start) * 1000)

        results = self._search_uncached(query, k, mode) if self._chunks and normalised else []
        self._cache.put(key, results)
        return SearchOutcome(list(results), False, (time.perf_counter() - start) * 1000)

    def _search_uncached(self, query: str, k: int, mode: Mode) -> list[SearchResult]:
        pool = max(k * _CANDIDATE_FACTOR, _MIN_CANDIDATES)
        bm25_hits = self._bm25.search(tokenize(query), pool if mode == "hybrid" else k)
        vector_hits: list[tuple[int, float]] = []
        if mode in ("vector", "hybrid") and self._vectors is not None:
            query_vec = self.embedder.embed([query])[0]
            vector_hits = self._vectors.search(query_vec, pool if mode == "hybrid" else k)

        if mode == "bm25":
            ranked = bm25_hits
        elif mode == "vector":
            ranked = vector_hits
        elif mode == "hybrid":
            ranked = reciprocal_rank_fusion(
                [[i for i, _ in bm25_hits], [i for i, _ in vector_hits]]
            )[:k]
        else:
            raise ValueError(f"unknown retrieval mode: {mode!r}")
        return [SearchResult(self._chunks[i], score) for i, score in ranked[:k]]
