import numpy as np
import pytest

from documind.retrieval.hybrid import reciprocal_rank_fusion
from documind.retrieval.vector_store import VectorStore


def test_vector_search_orders_by_cosine():
    store = VectorStore(3)
    store.add([10, 11, 12], np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0]], dtype=np.float32))
    hits = store.search(np.array([1, 0.1, 0], dtype=np.float32), 3)
    assert [i for i, _ in hits] == [10, 12, 11]
    assert hits[0][1] > hits[1][1] > hits[2][1]


def test_cosine_ignores_magnitude():
    store = VectorStore(2)
    store.add([1], np.array([[5.0, 0.0]], dtype=np.float32))
    (_, score), = store.search(np.array([0.1, 0.0], dtype=np.float32), 1)
    assert score == pytest.approx(1.0)


def test_empty_store_and_shape_errors():
    store = VectorStore(2)
    assert store.search(np.array([1.0, 0.0]), 3) == []
    with pytest.raises(ValueError):
        store.add([1], np.zeros((1, 5), dtype=np.float32))
    with pytest.raises(ValueError):
        store.add([1, 2], np.zeros((1, 2), dtype=np.float32))


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([[1, 2, 3], [3, 1, 4]])
    order = [i for i, _ in fused]
    assert order[0] == 1  # high in both lists
    assert set(order) == {1, 2, 3, 4}


def test_rrf_scores_formula():
    fused = dict(reciprocal_rank_fusion([[7]], k=60))
    assert fused[7] == pytest.approx(1 / 61)
