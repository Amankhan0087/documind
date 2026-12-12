"""Reciprocal Rank Fusion (RRF) for combining ranked lists.

RRF scores an item as the sum over lists of ``1 / (k + rank)``. Because it uses
ranks only, no score normalisation between BM25 and cosine scales is needed.
"""

from __future__ import annotations

from collections.abc import Sequence


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]], k: int = 60
) -> list[tuple[int, float]]:
    """Fuse several best-first rankings of ids into one ``(id, score)`` ranking.

    Time O(total ranking length + m log m) for m distinct ids.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))
