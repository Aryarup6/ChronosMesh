"""Consistent-hashing ring for stable worker placement.

Problem:
  Adding/removing a worker should move only a bounded subset of keys.
Data structure:
  Sorted hash positions on a virtual-node ring.
Complexity:
  add/remove O(v log n), lookup O(log n), space O(n * replicas).
Why:
  Virtual nodes reduce hotspotting and maintain an even token distribution.
Trade-off:
  Rebalancing still requires per-key application policy; this ring does not migrate data.
"""

from __future__ import annotations

import bisect
import hashlib
from collections.abc import Iterable


class ConsistentHashRing:
    """Deterministic consistent-hash ring."""

    def __init__(self, virtual_nodes: int = 128) -> None:
        if virtual_nodes <= 0:
            raise ValueError("virtual_nodes must be positive")
        self.virtual_nodes = virtual_nodes
        self._ring: dict[int, str] = {}
        self._positions: list[int] = []

    @staticmethod
    def _hash(value: str) -> int:
        digest = hashlib.sha256(value.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big")

    def add(self, node: str) -> None:
        """Add virtual nodes; O(v log n)."""
        for replica in range(self.virtual_nodes):
            position = self._hash(f"{node}#{replica}")
            self._ring[position] = node
            bisect.insort(self._positions, position)

    def remove(self, node: str) -> None:
        """Remove virtual nodes; O(v log n)."""
        for replica in range(self.virtual_nodes):
            position = self._hash(f"{node}#{replica}")
            if self._ring.pop(position, None) is not None:
                self._positions.remove(position)

    def get_node(self, key: str) -> str | None:
        """Find the first ring node clockwise; O(log n)."""
        if not self._positions:
            return None
        position = self._hash(key)
        index = bisect.bisect_left(self._positions, position)
        if index == len(self._positions):
            index = 0
        return self._ring[self._positions[index]]

    def get_nodes(self) -> Iterable[str]:
        """Return unique node names; O(n)."""
        return sorted(set(self._ring.values()))
