"""Prefix-aware routing for distributed inference requests.

Problem:
  Keep requests sharing a system/tool prefix on one worker while selecting a
  healthy model adapter and falling back when a worker has no usable adapter.
Data structures:
  RadixTrie selects the longest configured route; ConsistentHashRing orders
  worker candidates; PluginRegistry resolves a worker- or tier-level
  ModelAdapter.
Complexity:
  For prompt length P, ring tokens M, worker count N, and prefix length L,
  route is O(P + log M + M + N) worst case and route registration is O(L).
  Registry lookup is O(1) average; router state is O(R), where R is the
  number of routes, plus O(T) trie storage for T configured prefix characters.
Product metrics:
  Cost Reduction benefits from keeping repeated prefixes on warm workers.
  Zero-Downtime Reliability benefits from skipping workers without a usable
  adapter and routing to the next registered worker.

ASCII:
  [prompt] -> [RadixTrie] -> [matched prefix] -> [hash ring] -> [registry]
                                                           -> [adapter]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Collection

from core.dsa.consistent_hash_ring import ConsistentHashRing
from core.dsa.trie import RadixTrie
from core.registry.protocols import ModelAdapter
from core.registry.registry import PluginRegistry


class RoutingError(RuntimeError):
    """Raised when a prompt cannot be routed to a registered model adapter."""


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    """Selected route and whether it reused the prior worker for this prefix.

    cache_locality_hit tracks routing affinity, not an observed KV-cache hit.
    """

    matched_prefix: str
    target_node: str
    selected_tier: str
    cache_locality_hit: bool


class PrefixRouter:
    """Route prompt prefixes to ring workers and resolve their model adapters."""

    def __init__(
        self,
        ring: ConsistentHashRing,
        registry: PluginRegistry,
        *,
        adapter_kind: str = "model",
        trie: RadixTrie | None = None,
    ) -> None:
        if not adapter_kind:
            raise ValueError("adapter_kind is required")
        self.ring = ring
        self.registry = registry
        self.adapter_kind = adapter_kind
        self._routes = trie if trie is not None else RadixTrie()
        self._last_target_by_prefix: dict[str, str] = {}

    def register_route(self, prefix: str, selected_tier: str) -> None:
        """Register a prompt prefix and its selected model tier; O(L)."""
        if not prefix:
            raise ValueError("prefix is required")
        if not selected_tier:
            raise ValueError("selected_tier is required")
        self._routes.insert(prefix, selected_tier)

    def delete_route(self, prefix: str) -> bool:
        """Delete a route prefix and its remembered affinity; O(L)."""
        deleted = self._routes.delete(prefix)
        if deleted:
            self._last_target_by_prefix.pop(prefix, None)
        return deleted

    def route(
        self,
        prompt: str,
        *,
        selected_tier: str | None = None,
        excluded_nodes: Collection[str] | None = None,
    ) -> RoutingDecision:
        """Choose the first non-excluded worker with an adapter."""
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        if selected_tier is not None and not selected_tier:
            raise ValueError("selected_tier cannot be empty")
        match = self._routes.longest_prefix(prompt)
        if match is None:
            raise RoutingError("No route prefix matches the prompt")

        matched_prefix, route_tier = match
        if not isinstance(route_tier, str):
            raise RoutingError("The matched route has an invalid selected tier")
        tier = selected_tier if selected_tier is not None else route_tier

        candidates = self.ring.get_nodes(matched_prefix, self.ring.node_count)
        if not candidates:
            raise RoutingError("No worker nodes are available")

        excluded = set(excluded_nodes or ())
        for node_id in candidates:
            if node_id in excluded:
                continue
            if self._get_adapter(node_id, tier) is None:
                continue
            previous_node = self._last_target_by_prefix.get(matched_prefix)
            self._last_target_by_prefix[matched_prefix] = node_id
            return RoutingDecision(
                matched_prefix=matched_prefix,
                target_node=node_id,
                selected_tier=tier,
                cache_locality_hit=previous_node == node_id,
            )

        raise RoutingError(
            f"No registered {self.adapter_kind!r} ModelAdapter is available "
            f"for tier {tier!r} and prefix {matched_prefix!r}"
        )

    def resolve_adapter(self, decision: RoutingDecision) -> ModelAdapter:
        """Resolve the selected adapter; O(1) average registry lookup."""
        adapter = self._get_adapter(decision.target_node, decision.selected_tier)
        if adapter is None:
            raise RoutingError(
                f"ModelAdapter for selected node {decision.target_node!r} "
                "is no longer available"
            )
        return adapter

    def _get_adapter(
        self, node_id: str, selected_tier: str
    ) -> ModelAdapter | None:
        for name in (node_id, selected_tier):
            plugin: Any = self.registry.get(self.adapter_kind, name)
            if (
                isinstance(plugin, ModelAdapter)
                and plugin.metadata.kind in {"model", selected_tier}
            ):
                return plugin
        return None
