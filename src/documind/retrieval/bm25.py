"""Okapi BM25 ranking over an :class:`InvertedIndex`.

Scoring a query touches only the postings of its terms, so the cost is
O(sum of postings sizes), not O(corpus size).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from documind.retrieval.inverted_index import InvertedIndex
from documind.retrieval.topk import top_k


class BM25:
    """BM25 scorer with configurable ``k1`` (term saturation) and ``b`` (length norm)."""

    def __init__(self, index: InvertedIndex, k1: float = 1.5, b: float = 0.75) -> None:
        if k1 < 0 or not 0.0 <= b <= 1.0:
            raise ValueError("k1 must be >= 0 and b must be within [0, 1]")
        self.index = index
        self.k1 = k1
        self.b = b

    def idf(self, term: str) -> float:
        """Inverse document frequency (the non-negative Lucene variant)."""
        n = self.index.num_docs
        df = self.index.doc_freq(term)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def score(self, query_tokens: Sequence[str]) -> dict[int, float]:
        """Score every document that contains at least one query term."""
        scores: dict[int, float] = {}
        avg_len = self.index.avg_doc_length or 1.0
        for term in dict.fromkeys(query_tokens):  # unique terms, order preserved
            postings = self.index.postings(term)
            if not postings:
                continue
            idf = self.idf(term)
            for doc_id, tf in postings.items():
                norm = 1.0 - self.b + self.b * self.index.doc_length(doc_id) / avg_len
                scores[doc_id] = scores.get(doc_id, 0.0) + idf * tf * (self.k1 + 1.0) / (
                    tf + self.k1 * norm
                )
        return scores

    def search(self, query_tokens: Sequence[str], k: int) -> list[tuple[int, float]]:
        """Return the ``k`` best ``(doc_id, score)`` pairs, best first."""
        return top_k(self.score(query_tokens).items(), k)
