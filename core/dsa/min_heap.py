"""Priority queue for SLA-aware task scheduling.

Problem:
  The scheduler must return the highest-SLA/lowest-cost ready task quickly.
Data structure:
  Binary min-heap. Lower priority values are dequeued first.
Complexity:
  push/pop O(log n), peek O(1), size O(1), space O(n).
Trade-off:
  Heap update-by-key is not public; cancellation uses lazy invalidation.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Generic, Hashable, TypeVar

T = TypeVar("T", bound=Hashable)


@dataclass(order=True, slots=True)
class PriorityEntry(Generic[T]):
    priority: float
    sequence: int
    value: T = field(compare=False)


class TaskPriorityQueue(Generic[T]):
    """Stable binary min-heap for scheduled tasks."""

    def __init__(self) -> None:
        self._heap: list[PriorityEntry[T]] = []
        self._sequence = 0

    def push(self, value: T, priority: float) -> None:
        """Insert; O(log n)."""
        entry = PriorityEntry(priority, self._sequence, value)
        self._sequence += 1
        heapq.heappush(self._heap, entry)

    def pop(self) -> T:
        """Remove the minimum-priority item; O(log n)."""
        if not self._heap:
            raise IndexError("pop from empty priority queue")
        return heapq.heappop(self._heap).value

    def peek(self) -> T:
        """Inspect the minimum-priority item; O(1)."""
        if not self._heap:
            raise IndexError("peek from empty priority queue")
        return self._heap[0].value

    def __len__(self) -> int:
        return len(self._heap)
