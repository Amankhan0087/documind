"""Hash-map inverted index: term -> {doc_id: term frequency}.

Adding a document costs O(L) for L tokens. Looking up a term's postings is
O(1) on average. Space is O(total distinct (term, document) pairs).
"""

from __future__ import annotations

from collections.abc import Sequence


class InvertedIndex:
    """Maps each term to the documents (chunks) that contain it."""

    def __init__(self) -> None:
        self._postings: dict[str, dict[int, int]] = {}
        self._doc_len: dict[int, int] = {}
        self._total_len = 0

    @property
    def num_docs(self) -> int:
        return len(self._doc_len)

    @property
    def avg_doc_length(self) -> float:
        return self._total_len / len(self._doc_len) if self._doc_len else 0.0

    def add_document(self, doc_id: int, tokens: Sequence[str]) -> None:
        """Index ``tokens`` under ``doc_id``. Each id may be added only once."""
        if doc_id in self._doc_len:
            raise ValueError(f"document id {doc_id} is already indexed")
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        for term, freq in counts.items():
            self._postings.setdefault(term, {})[doc_id] = freq
        self._doc_len[doc_id] = len(tokens)
        self._total_len += len(tokens)

    def postings(self, term: str) -> dict[int, int]:
        """Return ``{doc_id: term_frequency}`` for ``term`` (empty if unseen)."""
        return self._postings.get(term, {})

    def doc_freq(self, term: str) -> int:
        """Number of documents containing ``term``."""
        return len(self._postings.get(term, ()))

    def doc_length(self, doc_id: int) -> int:
        return self._doc_len[doc_id]

    def clear(self) -> None:
        self._postings.clear()
        self._doc_len.clear()
        self._total_len = 0
