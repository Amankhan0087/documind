"""Hand-written binary min-heap and a fixed-size top-k selector.

Selecting the k best of n scored items with a size-k min-heap costs
O(n log k) time and O(k) space, versus O(n log n) to sort everything.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Generic, TypeVar

T = TypeVar("T")


class MinHeap(Generic[T]):
    """Array-backed binary min-heap ordered by ``(priority, tiebreak)``.

    ``push`` and ``pop`` are O(log n); ``peek`` is O(1).
    """

    def __init__(self) -> None:
        self._data: list[tuple[float, int, T]] = []

    def __len__(self) -> int:
        return len(self._data)

    def peek(self) -> tuple[float, int, T]:
        """Return the smallest entry without removing it."""
        if not self._data:
            raise IndexError("peek from an empty heap")
        return self._data[0]

    def push(self, priority: float, tiebreak: int, item: T) -> None:
        self._data.append((priority, tiebreak, item))
        self._sift_up(len(self._data) - 1)

    def pop(self) -> tuple[float, int, T]:
        """Remove and return the smallest entry."""
        if not self._data:
            raise IndexError("pop from an empty heap")
        smallest = self._data[0]
        last = self._data.pop()
        if self._data:
            self._data[0] = last
            self._sift_down(0)
        return smallest

    def replace_root(self, priority: float, tiebreak: int, item: T) -> tuple[float, int, T]:
        """Replace the smallest entry with a new one (a pop and push in one pass)."""
        if not self._data:
            raise IndexError("replace_root on an empty heap")
        smallest = self._data[0]
        self._data[0] = (priority, tiebreak, item)
        self._sift_down(0)
        return smallest

    def items(self) -> list[tuple[float, int, T]]:
        """Return all entries in heap (not sorted) order."""
        return list(self._data)

    @staticmethod
    def _less(a: tuple[float, int, T], b: tuple[float, int, T]) -> bool:
        return (a[0], a[1]) < (b[0], b[1])

    def _sift_up(self, index: int) -> None:
        data = self._data
        while index > 0:
            parent = (index - 1) // 2
            if not self._less(data[index], data[parent]):
                break
            data[index], data[parent] = data[parent], data[index]
            index = parent

    def _sift_down(self, index: int) -> None:
        data = self._data
        size = len(data)
        while True:
            left = 2 * index + 1
            right = left + 1
            smallest = index
            if left < size and self._less(data[left], data[smallest]):
                smallest = left
            if right < size and self._less(data[right], data[smallest]):
                smallest = right
            if smallest == index:
                return
            data[index], data[smallest] = data[smallest], data[index]
            index = smallest


def top_k(scored: Iterable[tuple[T, float]], k: int) -> list[tuple[T, float]]:
    """Return the ``k`` highest-scoring ``(item, score)`` pairs, best first.

    Ties are broken in favour of the item that appeared earlier in ``scored``.
    Time O(n log k), space O(k).
    """
    if k <= 0:
        return []
    heap: MinHeap[T] = MinHeap()
    for seq, (item, score) in enumerate(scored):
        tiebreak = -seq  # later items are "smaller" so they are evicted first on ties
        if len(heap) < k:
            heap.push(score, tiebreak, item)
        else:
            root = heap.peek()
            if (score, tiebreak) > (root[0], root[1]):
                heap.replace_root(score, tiebreak, item)
    ordered = sorted(heap.items(), key=lambda entry: (-entry[0], -entry[1]))
    return [(entry[2], entry[0]) for entry in ordered]
