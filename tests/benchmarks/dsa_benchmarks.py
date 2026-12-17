"""Mini benchmark for Phase 1 data structures.

Run:
  python tests/benchmarks/dsa_benchmarks.py
"""

from __future__ import annotations

import time

from core.dsa.lru import LRUCache
from core.dsa.min_heap import TaskPriorityQueue
from core.dsa.ring import ConsistentHashRing


def timed(label: str, operation: object, repetitions: int = 100_000) -> None:
    start = time.perf_counter()
    for index in range(repetitions):
        operation(index)  # type: ignore[operator]
    elapsed = time.perf_counter() - start
    print(f"{label}: {elapsed:.4f}s for {repetitions:,} operations")


def main() -> None:
    cache: LRUCache[int, int] = LRUCache(1_024)
    timed("LRU put/get", lambda index: (cache.put(index, index), cache.get(index)))

    queue: TaskPriorityQueue[int] = TaskPriorityQueue()
    for index in range(10_000):
        queue.push(index, float(index))
    start = time.perf_counter()
    for _ in range(10_000):
        queue.pop()
    print(f"Heap pop: {time.perf_counter() - start:.4f}s for 10,000 operations")

    ring = ConsistentHashRing()
    for worker in range(16):
        ring.add(f"worker-{worker}")
    start = time.perf_counter()
    for index in range(100_000):
        ring.get_node(f"request-{index}")
    print(f"Hash-ring lookup: {time.perf_counter() - start:.4f}s for 100,000 operations")


if __name__ == "__main__":
    main()
