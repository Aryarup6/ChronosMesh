"""Exact cache implemented with a doubly linked list and hash map.

Problem:
  Repeated inference prompts and configuration lookups should be O(1).
Data structure:
  OrderedDict provides insertion order and O(1) lookup/move/remove operations.
  Internally this is backed by a hash table and doubly linked list.
Complexity:
  get/set/delete O(1) average; iteration O(n); space O(capacity).
Trade-off:
  Evicts the least recently used item; no semantic similarity is inferred here.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Generic, Hashable, TypeVar

K = TypeVar("K", bound=Hashable)
V = TypeVar("V")


class LRUCache(Generic[K, V]):
    """Thread-compatible exact cache for non-concurrent use."""

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._items: OrderedDict[K, V] = OrderedDict()

    def get(self, key: K) -> V | None:
        """Get and mark recently used. O(1) average."""
        if key not in self._items:
            return None
        value = self._items.pop(key)
        self._items[key] = value
        return value

    def put(self, key: K, value: V) -> None:
        """Insert or refresh an item. O(1) average."""
        if key in self._items:
            self._items.pop(key)
        self._items[key] = value
        if len(self._items) > self.capacity:
            self._items.popitem(last=False)

    def delete(self, key: K) -> bool:
        """Delete an item. O(1) average."""
        if key not in self._items:
            return False
        del self._items[key]
        return True

    def clear(self) -> None:
        """Clear all entries. O(n)."""
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)
