from dataclasses import dataclass
from typing import Any

from core.dsa.consistent_hash_ring import ConsistentHashRing
from core.registry.protocols import PluginMetadata
from core.registry.registry import PluginRegistry
from core.router.prefix_router import PrefixRouter


@dataclass
class DummyModelAdapter:
    metadata: PluginMetadata

    async def predict(self, payload: Any) -> Any:
        return payload


def build_router(
    nodes: tuple[str, ...] = ("worker-a", "worker-b", "worker-c"),
) -> tuple[PrefixRouter, ConsistentHashRing, PluginRegistry]:
    ring = ConsistentHashRing(vnodes=64)
    registry = PluginRegistry()
    for node_id in nodes:
        ring.add_node(node_id)
        registry.register(
            "model",
            node_id,
            DummyModelAdapter(PluginMetadata(node_id, "1", "model")),
        )

    router = PrefixRouter(ring, registry)
    router.register_route("system:assistant", "balanced")
    return router, ring, registry


def test_same_system_prefix_routes_to_same_worker() -> None:
    router, _, _ = build_router()

    first = router.route("system:assistant\nQuestion: summarize this")
    second = router.route("system:assistant\nQuestion: translate this")

    assert first.matched_prefix == "system:assistant"
    assert second.matched_prefix == "system:assistant"
    assert first.target_node == second.target_node
    assert first.selected_tier == "balanced"
    assert not first.cache_locality_hit
    assert second.cache_locality_hit


def test_removing_primary_worker_fails_over_to_next_ring_node() -> None:
    router, ring, _ = build_router()
    prefix = "system:assistant"
    primary = router.route(f"{prefix}\nQuestion: first")
    previous_order = ring.get_nodes(prefix, ring.node_count)
    next_node = previous_order[1]

    ring.remove_node(primary.target_node)
    failed_over = router.route(f"{prefix}\nQuestion: second")

    assert failed_over.target_node == next_node
    assert failed_over.target_node != primary.target_node
    assert not failed_over.cache_locality_hit


def test_missing_primary_adapter_falls_back_to_next_registered_adapter() -> None:
    router, ring, registry = build_router()
    prefix = "system:assistant"
    primary_node = ring.get_node(prefix)
    assert primary_node is not None
    registry.unregister("model", primary_node)

    candidates = ring.get_nodes(prefix, ring.node_count)
    decision = router.route(f"{prefix}\nQuestion: fallback")

    assert decision.target_node == candidates[1]
    assert not decision.cache_locality_hit
    assert router.resolve_adapter(decision).metadata.name == candidates[1]
