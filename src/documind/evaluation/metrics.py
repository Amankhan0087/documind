"""Retrieval metrics over a labelled question set."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from documind.models import SearchResult


@dataclass(frozen=True)
class Example:
    question: str
    doc: str
    page: int


def first_relevant_rank(results: Sequence[SearchResult], example: Example) -> int | None:
    """1-based rank of the first result from the expected (doc, page), else ``None``."""
    for rank, result in enumerate(results, start=1):
        if result.chunk.doc_name == example.doc and result.chunk.page == example.page:
            return rank
    return None


def recall_at_k(ranks: Sequence[int | None], k: int) -> float:
    """Fraction of questions whose expected source appears in the top ``k``."""
    if not ranks:
        return 0.0
    return sum(1 for r in ranks if r is not None and r <= k) / len(ranks)


def mean_reciprocal_rank(ranks: Sequence[int | None]) -> float:
    """Mean of ``1/rank`` (0 when the expected source was not retrieved)."""
    if not ranks:
        return 0.0
    return sum(1.0 / r for r in ranks if r is not None) / len(ranks)
