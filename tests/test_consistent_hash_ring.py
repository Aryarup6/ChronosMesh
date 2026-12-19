from collections import Counter

import pytest

from core.dsa.consistent_hash_ring import ConsistentHashRing


def test_ring_evenly_distributes_keys_across_nodes() -> None:
    ring = ConsistentHashRing(vnodes=128)
    for node_id in ("worker-a", "worker-b", "worker-c", "worker-d"):
        ring.add_node(node_id)

    assignments = Counter(
        ring.get_node(f"request-{index}") for index in range(8_000)
    )

    assert set(assignments) == {"worker-a", "worker-b", "worker-c", "worker-d"}
    assert all(1_400 <= count <= 2_600 for count in assignments.values())


def test_ring_weights_affect_key_distribution() -> None:
    ring = ConsistentHashRing(vnodes=128)
    ring.add_node("standard", weight=1)
    ring.add_node("double-capacity", weight=2)

    assignments = Counter(
        ring.get_node(f"request-{index}") for index in range(9_000)
    )

    assert 2_500 <= assignments["standard"] <= 3_500
    assert 5_500 <= assignments["double-capacity"] <= 6_500


def test_removing_node_only_remaps_its_keys() -> None:
    ring = ConsistentHashRing(vnodes=128)
    for node_id in ("worker-a", "worker-b", "worker-c"):
        ring.add_node(node_id)
    keys = [f"request-{index}" for index in range(5_000)]
    previous = {key: ring.get_node(key) for key in keys}

    ring.remove_node("worker-b")

    for key in keys:
        current = ring.get_node(key)
        if previous[key] == "worker-b":
            assert current in {"worker-a", "worker-c"}
        else:
            assert current == previous[key]


def test_get_nodes_returns_distinct_fallback_nodes_in_ring_order() -> None:
    ring = ConsistentHashRing(vnodes=32)
    for node_id in ("worker-a", "worker-b", "worker-c"):
        ring.add_node(node_id)

    fallback = ring.get_nodes("request-42", 3)

    assert len(fallback) == 3
    assert len(set(fallback)) == 3
    assert fallback[0] == ring.get_node("request-42")
    assert ring.get_nodes("request-42", 10) == fallback


def test_empty_ring_and_empty_fallback_are_safe() -> None:
    ring = ConsistentHashRing()

    assert ring.get_node("request-42") is None
    assert ring.get_nodes("request-42", 3) == []
    assert ring.get_nodes("request-42", 0) == []

    ring.add_node("worker-only")
    assert ring.get_nodes("request-42", 3) == ["worker-only"]
    ring.remove_node("worker-only")
    assert ring.get_node("request-42") is None


def test_ring_rejects_non_positive_virtual_node_counts_and_weights() -> None:
    with pytest.raises(ValueError, match="vnodes"):
        ConsistentHashRing(vnodes=0)

    ring = ConsistentHashRing()
    with pytest.raises(ValueError, match="weight"):
        ring.add_node("worker-a", weight=0)
    with pytest.raises(ValueError, match="count"):
        ring.get_nodes("request-42", -1)
