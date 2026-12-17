"""Two-tier cache primitives.

Problem:
  Exact keys miss when prompts are semantically equivalent.
Data structure:
  LRU for exact hits plus a brute-force cosine vector index.
Complexity:
  exact get/put O(1); semantic search O(n*d), space O(n*d).
Future-proof:
  VectorStoreProtocol allows a future HNSW/ANN implementation without changing callers.
"""

from __future__ import annotations

import math
from typing import Any

from core.dsa.lru import LRUCache
from core.registry.protocols import VectorStoreProtocol


def cosine_similarity(left: list[float], right: list[float]) -> float:
    """Cosine similarity; O(d)."""
    if len(left) != len(right):
        raise ValueError("vectors must have equal dimensions")
    dot = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


class BruteForceVectorStore:
    """Transparent replacement for Phase 1; swap via VectorStoreProtocol."""

    def __init__(self) -> None:
        self._items: dict[str, tuple[list[float], Any]] = {}

    async def add(self, key: str, vector: list[float], payload: Any) -> None:
        self._items[key] = (vector, payload)

    async def search(
        self, vector: list[float], limit: int = 1
    ) -> list[tuple[str, float, Any]]:
        if limit <= 0:
            return []
        ranked = [
            (key, cosine_similarity(vector, stored), payload)
            for key, (stored, payload) in self._items.items()
        ]
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[:limit]


class TwoTierCache:
    """Exact first, semantic second."""

    def __init__(
        self,
        exact_capacity: int,
        vector_store: VectorStoreProtocol,
        similarity_threshold: float = 0.90,
    ) -> None:
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1")
        self.exact: LRUCache[str, Any] = LRUCache(exact_capacity)
        self.vector_store = vector_store
        self.similarity_threshold = similarity_threshold

    async def get_exact(self, key: str) -> Any | None:
        return self.exact.get(key)

    async def put_exact(self, key: str, value: Any) -> None:
        self.exact.put(key, value)

    async def get_semantic(
        self, vector: list[float]
    ) -> tuple[str, float, Any] | None:
        matches = await self.vector_store.search(vector, limit=1)
        if not matches:
            return None
        key, score, payload = matches[0]
        if score < self.similarity_threshold:
            return None
        return key, score, payload

    async def put_semantic(
        self, key: str, vector: list[float], payload: Any
    ) -> None:
        await self.vector_store.add(key, vector, payload)
