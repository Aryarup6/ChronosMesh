"""Weighted consistent-hash ring for distributed worker placement.

Problem:
  Scale workers without invalidating every key-to-worker assignment.
Data structure:
  A sorted list of virtual-token hashes, with each token mapped to a node.
  Virtual tokens spread each worker around the ring; weights allocate more
  tokens to workers with greater capacity.
Complexity:
  Let N be the node count, V the per-node virtual-node count, M the total
  tokens (N*V for equal weights), and K one node's token count. get_node is
  O(log(N*V)) for equal weights; get_nodes is O(log M + M) worst case because
  it may scan the ring to collect distinct fallback nodes. Add/remove are
  O(K * (M + K)) because sorted-list insertions/deletions shift elements.
  Space is O(M).
Why and trade-off:
  Adding a worker captures only the clockwise key ranges before its tokens;
  removing one moves only keys in its ranges to the next live token. This
  avoids a global remap and helps keep unaffected worker caches warm. More
  virtual nodes improve balance but increase ring memory and update work.
Product metrics:
  Cost Reduction benefits when stable placement preserves warm caches.
  Zero-Downtime Reliability benefits when fallback routing selects replicas
  after a worker is removed or becomes unavailable.

ASCII:
  [key] -> bisect -> (worker-a) -> (worker-b) -> (worker-c)
                clockwise fallback order
"""

from __future__ import annotations

import bisect
import hashlib

_Token = tuple[int, str, int]


class ConsistentHashRing:
    """Route keys to weighted virtual nodes on a deterministic hash ring."""

    def __init__(self, vnodes: int = 128) -> None:
        if not isinstance(vnodes, int) or isinstance(vnodes, bool) or vnodes <= 0:
            raise ValueError("vnodes must be a positive integer")
        self.vnodes = vnodes
        self._positions: list[_Token] = []
        self._node_positions: dict[str, list[_Token]] = {}
        self._node_weights: dict[str, int] = {}

    @staticmethod
    def _hash(value: str) -> int:
        digest = hashlib.sha256(value.encode("utf-8")).digest()
        return int.from_bytes(digest[:8], "big")

    @property
    def node_count(self) -> int:
        """Return the number of registered nodes; O(1)."""
        return len(self._node_weights)

    def add_node(self, node_id: str, weight: int = 1) -> None:
        """Add a node or update its capacity weight."""
        if not isinstance(node_id, str) or not node_id:
            raise ValueError("node_id must be a non-empty string")
        if not isinstance(weight, int) or isinstance(weight, bool) or weight <= 0:
            raise ValueError("weight must be a positive integer")
        if self._node_weights.get(node_id) == weight:
            return
        if node_id in self._node_weights:
            self.remove_node(node_id)

        positions: list[_Token] = []
        for replica in range(self.vnodes * weight):
            token = (self._hash(f"{node_id}#{replica}"), node_id, replica)
            bisect.insort(self._positions, token)
            positions.append(token)

        self._node_positions[node_id] = positions
        self._node_weights[node_id] = weight

    def remove_node(self, node_id: str) -> None:
        """Remove a node and its virtual tokens; absent nodes are ignored."""
        positions = self._node_positions.pop(node_id, None)
        if positions is None:
            return
        del self._node_weights[node_id]
        for token in positions:
            index = bisect.bisect_left(self._positions, token)
            if index == len(self._positions) or self._positions[index] != token:
                raise RuntimeError("ring token index is inconsistent")
            del self._positions[index]

    def get_node(self, key: str) -> str | None:
        """Return the first clockwise node for a key; O(log M)."""
        if not isinstance(key, str):
            raise ValueError("key must be a string")
        if not self._positions:
            return None
        key_hash = self._hash(key)
        index = bisect.bisect_left(
            self._positions, key_hash, key=lambda token: token[0]
        )
        if index == len(self._positions):
            index = 0
        return self._positions[index][1]

    def get_nodes(self, key: str, count: int) -> list[str]:
        """Return up to count distinct nodes in clockwise fallback order."""
        if not isinstance(key, str):
            raise ValueError("key must be a string")
        if not isinstance(count, int) or isinstance(count, bool):
            raise ValueError("count must be a non-negative integer")
        if count < 0:
            raise ValueError("count must be a non-negative integer")
        if count == 0 or not self._positions:
            return []

        key_hash = self._hash(key)
        start = bisect.bisect_left(
            self._positions, key_hash, key=lambda token: token[0]
        )
        if start == len(self._positions):
            start = 0

        nodes: list[str] = []
        seen: set[str] = set()
        for offset in range(len(self._positions)):
            node_id = self._positions[(start + offset) % len(self._positions)][1]
            if node_id not in seen:
                nodes.append(node_id)
                seen.add(node_id)
                if len(nodes) == count:
                    break
        return nodes
