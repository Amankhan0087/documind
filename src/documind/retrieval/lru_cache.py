"""Least-recently-used cache built from a hash map and a doubly linked list.

Both ``get`` and ``put`` run in O(1): the dict finds a node directly and the
linked list keeps nodes ordered by recency, so moving a node to the front and
evicting from the back are pointer updates.
"""

from __future__ import annotations

from typing import Generic, TypeVar

K = TypeVar("K")
V = TypeVar("V")

_MISSING = object()


class _Node(Generic[K, V]):
    __slots__ = ("key", "value", "prev", "next")

    def __init__(self, key: K | None, value: V | None) -> None:
        self.key = key
        self.value = value
        self.prev: _Node[K, V] | None = None
        self.next: _Node[K, V] | None = None


class LRUCache(Generic[K, V]):
    """Fixed-capacity cache that evicts the least recently used entry."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be a positive integer")
        self.capacity = capacity
        self.hits = 0
        self.misses = 0
        self._map: dict[K, _Node[K, V]] = {}
        # Sentinel nodes remove special cases for empty/one-element lists.
        self._head: _Node[K, V] = _Node(None, None)  # most recently used side
        self._tail: _Node[K, V] = _Node(None, None)  # least recently used side
        self._head.next = self._tail
        self._tail.prev = self._head

    def __len__(self) -> int:
        return len(self._map)

    def __contains__(self, key: object) -> bool:
        return key in self._map

    def get(self, key: K, default: V | None = None) -> V | None:
        """Return the value for ``key`` and mark it most recently used."""
        node = self._map.get(key)
        if node is None:
            self.misses += 1
            return default
        self.hits += 1
        self._unlink(node)
        self._push_front(node)
        return node.value

    def put(self, key: K, value: V) -> None:
        """Insert or update ``key``; evict the least recently used entry if full."""
        node = self._map.get(key)
        if node is not None:
            node.value = value
            self._unlink(node)
            self._push_front(node)
            return
        if len(self._map) >= self.capacity:
            lru = self._tail.prev
            assert lru is not None and lru is not self._head
            self._unlink(lru)
            del self._map[lru.key]  # type: ignore[arg-type]
        node = _Node(key, value)
        self._map[key] = node
        self._push_front(node)

    def clear(self) -> None:
        """Drop every entry (hit/miss counters are kept)."""
        self._map.clear()
        self._head.next = self._tail
        self._tail.prev = self._head

    def keys_by_recency(self) -> list[K]:
        """Return keys from most to least recently used (useful for tests)."""
        keys: list[K] = []
        node = self._head.next
        while node is not None and node is not self._tail:
            keys.append(node.key)  # type: ignore[arg-type]
            node = node.next
        return keys

    def _unlink(self, node: _Node[K, V]) -> None:
        assert node.prev is not None and node.next is not None
        node.prev.next = node.next
        node.next.prev = node.prev

    def _push_front(self, node: _Node[K, V]) -> None:
        first = self._head.next
        assert first is not None
        node.prev = self._head
        node.next = first
        self._head.next = node
        first.prev = node
