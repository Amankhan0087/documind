import pytest

from documind.retrieval.lru_cache import LRUCache


def test_get_and_put():
    cache = LRUCache[str, int](2)
    cache.put("a", 1)
    assert cache.get("a") == 1
    assert cache.get("missing") is None
    assert cache.get("missing", 7) == 7


def test_evicts_least_recently_used():
    cache = LRUCache[str, int](2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.get("a")  # b is now least recently used
    cache.put("c", 3)
    assert "b" not in cache
    assert "a" in cache and "c" in cache
    assert len(cache) == 2


def test_update_existing_key_refreshes_recency():
    cache = LRUCache[str, int](2)
    cache.put("a", 1)
    cache.put("b", 2)
    cache.put("a", 10)  # refresh a
    cache.put("c", 3)  # evicts b
    assert cache.get("a") == 10
    assert "b" not in cache


def test_recency_order():
    cache = LRUCache[int, int](3)
    for i in (1, 2, 3):
        cache.put(i, i)
    cache.get(1)
    assert cache.keys_by_recency() == [1, 3, 2]


def test_capacity_one():
    cache = LRUCache[str, int](1)
    cache.put("a", 1)
    cache.put("b", 2)
    assert "a" not in cache
    assert cache.get("b") == 2


def test_hit_miss_counters_and_clear():
    cache = LRUCache[str, int](2)
    cache.put("a", 1)
    cache.get("a")
    cache.get("x")
    assert (cache.hits, cache.misses) == (1, 1)
    cache.clear()
    assert len(cache) == 0
    cache.put("z", 1)
    assert cache.get("z") == 1


def test_invalid_capacity():
    with pytest.raises(ValueError):
        LRUCache(0)
