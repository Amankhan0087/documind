"""Exact cosine-similarity vector search written with NumPy.

Vectors are L2-normalised on insertion, so cosine similarity of a query with
every stored vector is a single matrix-vector product, O(n * d). The best k are
then picked with the size-k min-heap in O(n log k).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from documind.retrieval.topk import top_k


def _normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return matrix / norms


class VectorStore:
    """In-memory store of unit vectors with exact nearest-neighbour search."""

    def __init__(self, dim: int) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self._ids: list[int] = []
        self._matrix = np.empty((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return len(self._ids)

    def add(self, ids: Sequence[int], vectors: np.ndarray) -> None:
        """Append ``vectors`` (shape ``(len(ids), dim)``) under ``ids``."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"expected vectors of shape (n, {self.dim}), got {vectors.shape}")
        if vectors.shape[0] != len(ids):
            raise ValueError("number of ids must match number of vectors")
        self._matrix = np.vstack([self._matrix, _normalise(vectors)])
        self._ids.extend(ids)

    def search(self, query: np.ndarray, k: int) -> list[tuple[int, float]]:
        """Return the ``k`` most similar ``(id, cosine)`` pairs, best first."""
        if not self._ids:
            return []
        q = np.asarray(query, dtype=np.float32).reshape(1, -1)
        if q.shape[1] != self.dim:
            raise ValueError(f"query has dimension {q.shape[1]}, expected {self.dim}")
        sims = self._matrix @ _normalise(q)[0]
        return top_k(zip(self._ids, sims.tolist(), strict=True), k)

    def clear(self) -> None:
        self._ids = []
        self._matrix = np.empty((0, self.dim), dtype=np.float32)
