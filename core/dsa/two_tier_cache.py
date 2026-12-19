"""Exact LRU and bounded semantic cache for reusable inference results.

Problem:
  Avoid paying inference cost again for repeated or near-duplicate prompts.
Data structures:
  Tier 1 is a hash map plus a doubly linked list. Tier 2 is a bounded,
  recency-ordered vector buffer scanned with cosine similarity.
Complexity:
  LRU get/put and exact map lookup are O(1) average after prompt
  normalization (which is O(P)). Semantic lookup is O(N*D), where N is the
  bounded vector count and D is embedding dimension. Space is O(C + N*D).
Product metrics:
  Cost Reduction improves when cached answers avoid repeated model calls.
  TTFT / P99 Latency improves when an exact or semantic hit avoids inference.

ASCII:
  [prompt] -> normalize -> [LRU exact] --hit--> [answer]
                                  | miss
                                  v
                         [bounded cosine scan] -> [answer / miss]
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any, Generic, Hashable, Literal, Sequence, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")
CacheTier = Literal["exact", "semantic", "miss"]


class _Node(Generic[K, V]):
    __slots__ = ("key", "value", "previous", "next")

    def __init__(self, key: K, value: V) -> None:
        self.key = key
        self.value = value
        self.previous: _Node[K, V] | None = None
        self.next: _Node[K, V] | None = None


class LRUCache(Generic[K, V]):
    """O(1)-average LRU using a hash map and doubly linked list.

    The list head is least-recently-used and the tail is most-recently-used.
    """

    def __init__(self, max_size: int) -> None:
        if not isinstance(max_size, int) or isinstance(max_size, bool) or max_size <= 0:
            raise ValueError("max_size must be a positive integer")
        self.max_size = max_size
        self._nodes: dict[K, _Node[K, V]] = {}
        self._head: _Node[K, V] | None = None
        self._tail: _Node[K, V] | None = None

    @property
    def capacity(self) -> int:
        """Backward-compatible name for the configured maximum size."""
        return self.max_size

    def __contains__(self, key: object) -> bool:
        return key in self._nodes

    def __len__(self) -> int:
        return len(self._nodes)

    def get(self, key: K) -> V | None:
        """Return a value and promote it to most-recently-used; O(1) average."""
        node = self._nodes.get(key)
        if node is None:
            return None
        self._move_to_tail(node)
        return node.value

    def put(self, key: K, value: V) -> None:
        """Insert or update a value, evicting the oldest item if full; O(1)."""
        node = self._nodes.get(key)
        if node is not None:
            node.value = value
            self._move_to_tail(node)
            return

        node = _Node(key, value)
        self._nodes[key] = node
        self._append(node)
        if len(self._nodes) > self.max_size:
            oldest = self._head
            if oldest is None:
                raise RuntimeError("LRU list is inconsistent with its index")
            self._detach(oldest)
            del self._nodes[oldest.key]

    def delete(self, key: K) -> bool:
        """Remove a key if present; O(1) average."""
        node = self._nodes.pop(key, None)
        if node is None:
            return False
        self._detach(node)
        return True

    def clear(self) -> None:
        """Remove all entries; O(N)."""
        self._nodes.clear()
        self._head = None
        self._tail = None

    def _append(self, node: _Node[K, V]) -> None:
        node.previous = self._tail
        node.next = None
        if self._tail is None:
            self._head = node
        else:
            self._tail.next = node
        self._tail = node

    def _detach(self, node: _Node[K, V]) -> None:
        if node.previous is None:
            self._head = node.next
        else:
            node.previous.next = node.next

        if node.next is None:
            self._tail = node.previous
        else:
            node.next.previous = node.previous

        node.previous = None
        node.next = None

    def _move_to_tail(self, node: _Node[K, V]) -> None:
        if node is self._tail:
            return
        self._detach(node)
        self._append(node)


@dataclass(frozen=True, slots=True)
class CacheLookupResult:
    """Result of one cache lookup, including its tier and elapsed time."""

    hit: bool
    tier: CacheTier
    value: Any | None
    similarity: float
    lookup_ms: float


class TwoTierCache:
    """Exact normalized-prompt LRU followed by a bounded cosine scan."""

    def __init__(
        self,
        max_size: int = 256,
        semantic_capacity: int = 256,
        similarity_threshold: float = 0.90,
    ) -> None:
        if (
            not isinstance(semantic_capacity, int)
            or isinstance(semantic_capacity, bool)
            or semantic_capacity < 0
        ):
            raise ValueError("semantic_capacity must be a non-negative integer")
        if not 0.0 <= similarity_threshold <= 1.0:
            raise ValueError("similarity_threshold must be between 0 and 1")
        self.exact: LRUCache[str, Any] = LRUCache(max_size)
        self.semantic_capacity = semantic_capacity
        self.similarity_threshold = similarity_threshold
        self._semantic: OrderedDict[str, tuple[tuple[float, ...], Any]] = OrderedDict()
        self.exact_hits = 0
        self.semantic_hits = 0
        self.misses = 0

    @property
    def hit_ratio(self) -> float:
        """Fraction of completed lookups served by either tier."""
        lookups = self.exact_hits + self.semantic_hits + self.misses
        if lookups == 0:
            return 0.0
        return (self.exact_hits + self.semantic_hits) / lookups

    @property
    def semantic_size(self) -> int:
        """Current semantic entries; never exceeds semantic_capacity."""
        return len(self._semantic)

    def put(
        self,
        prompt: str,
        value: Any,
        vector: Sequence[float] | None = None,
    ) -> None:
        """Store the exact result and, when supplied, its semantic vector."""
        normalized = self.normalize_prompt(prompt)
        normalized_vector = self._normalize_vector(vector) if vector is not None else None
        self.exact.put(normalized, value)

        if normalized_vector is None or self.semantic_capacity == 0:
            self._semantic.pop(normalized, None)
            return

        self._semantic[normalized] = (normalized_vector, value)
        self._semantic.move_to_end(normalized)
        while len(self._semantic) > self.semantic_capacity:
            self._semantic.popitem(last=False)

    def lookup(
        self,
        prompt: str,
        vector: Sequence[float] | None = None,
    ) -> CacheLookupResult:
        """Try exact then semantic tiers and return timing plus hit metadata."""
        started = perf_counter_ns()
        normalized = self.normalize_prompt(prompt)
        if normalized in self.exact:
            value = self.exact.get(normalized)
            self.exact_hits += 1
            return self._result(
                started, hit=True, tier="exact", value=value, similarity=1.0
            )

        if vector is not None and self._semantic:
            query = self._normalize_vector(vector)
            best_key: str | None = None
            best_value: Any | None = None
            best_similarity = -1.0
            for key, (stored_vector, stored_value) in self._semantic.items():
                if len(query) != len(stored_vector):
                    continue
                similarity = cosine_similarity(query, stored_vector)
                if similarity > best_similarity:
                    best_key = key
                    best_value = stored_value
                    best_similarity = similarity

            if best_key is not None and best_similarity >= self.similarity_threshold:
                self._semantic.move_to_end(best_key)
                self.semantic_hits += 1
                return self._result(
                    started,
                    hit=True,
                    tier="semantic",
                    value=best_value,
                    similarity=best_similarity,
                )

        self.misses += 1
        return self._result(
            started, hit=False, tier="miss", value=None, similarity=0.0
        )

    def get(
        self,
        prompt: str,
        vector: Sequence[float] | None = None,
    ) -> CacheLookupResult:
        """Alias for lookup, preserving conventional cache call style."""
        return self.lookup(prompt, vector)

    def clear(self) -> None:
        """Remove cached values and reset lookup counters; O(C + N)."""
        self.exact.clear()
        self._semantic.clear()
        self.exact_hits = 0
        self.semantic_hits = 0
        self.misses = 0

    @staticmethod
    def normalize_prompt(prompt: str) -> str:
        """Case-fold and collapse whitespace so equivalent exact prompts match."""
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        normalized = " ".join(prompt.casefold().split())
        if not normalized:
            raise ValueError("prompt must not be empty")
        return normalized

    @staticmethod
    def _normalize_vector(vector: Sequence[float]) -> tuple[float, ...]:
        if len(vector) == 0:
            raise ValueError("vector must not be empty")
        try:
            values = tuple(float(component) for component in vector)
        except (TypeError, ValueError) as exc:
            raise ValueError("vector must contain numeric values") from exc
        if not all(math.isfinite(value) for value in values):
            raise ValueError("vector values must be finite")
        return values

    @staticmethod
    def _result(
        started: int,
        *,
        hit: bool,
        tier: CacheTier,
        value: Any | None,
        similarity: float,
    ) -> CacheLookupResult:
        elapsed_ms = (perf_counter_ns() - started) / 1_000_000
        return CacheLookupResult(
            hit=hit,
            tier=tier,
            value=value,
            similarity=similarity,
            lookup_ms=elapsed_ms,
        )


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Return cosine similarity in [-1, 1]; O(D)."""
    if len(left) != len(right):
        raise ValueError("vectors must have equal dimensions")
    dot = math.fsum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(math.fsum(value * value for value in left))
    right_norm = math.sqrt(math.fsum(value * value for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        return 0.0
    score = dot / (left_norm * right_norm)
    return max(-1.0, min(1.0, score))
