"""Compatibility API for the canonical weighted consistent-hash ring.

Legacy add/remove/get_nodes() callers are routed through the implementation in
consistent_hash_ring.py. The weighted virtual-token algorithm and its
complexities are documented there: get_node is O(log M), add/remove are
O(K * (M + K)), and storage is O(M).

Product metric: stable routing supports Cost Reduction by limiting cache churn.

ASCII:
  [legacy caller] -> [compatibility API] -> [weighted hash ring]
"""

from __future__ import annotations

from core.dsa.consistent_hash_ring import ConsistentHashRing as _ConsistentHashRing


class ConsistentHashRing(_ConsistentHashRing):
    """Preserve the original ring API while using the canonical implementation."""

    def __init__(self, virtual_nodes: int = 128) -> None:
        super().__init__(vnodes=virtual_nodes)

    def add(self, node: str) -> None:
        """Legacy alias for add_node."""
        self.add_node(node)

    def remove(self, node: str) -> None:
        """Legacy alias for remove_node."""
        self.remove_node(node)

    def get_nodes(self) -> list[str]:
        """List registered nodes as the original API did."""
        return sorted(self._node_weights)
