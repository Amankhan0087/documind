import random

import pytest

from documind.retrieval.topk import MinHeap, top_k


def test_min_heap_pops_in_order():
    heap = MinHeap[str]()
    values = [5, 3, 8, 1, 9, 2, 7]
    for i, v in enumerate(values):
        heap.push(v, i, str(v))
    popped = [heap.pop()[0] for _ in range(len(values))]
    assert popped == sorted(values)


def test_min_heap_empty_errors():
    heap = MinHeap[int]()
    with pytest.raises(IndexError):
        heap.pop()
    with pytest.raises(IndexError):
        heap.peek()


def test_top_k_basic():
    scored = [("a", 0.1), ("b", 0.9), ("c", 0.5), ("d", 0.7)]
    assert top_k(scored, 2) == [("b", 0.9), ("d", 0.7)]


def test_top_k_larger_than_input_and_nonpositive():
    scored = [("a", 1.0), ("b", 2.0)]
    assert top_k(scored, 10) == [("b", 2.0), ("a", 1.0)]
    assert top_k(scored, 0) == []
    assert top_k([], 3) == []


def test_top_k_ties_prefer_earlier_items():
    scored = [("a", 1.0), ("b", 1.0), ("c", 1.0)]
    assert [item for item, _ in top_k(scored, 2)] == ["a", "b"]


def test_top_k_matches_sorting_on_random_data():
    rng = random.Random(0)
    data = [(i, rng.random()) for i in range(500)]
    expected = sorted(data, key=lambda p: -p[1])[:10]
    assert top_k(data, 10) == expected
