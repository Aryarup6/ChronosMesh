from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from server.app import create_app


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app()) as test_client:
        yield test_client


def test_dashboard_and_static_page_are_served(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Phase 1: Core DSA &amp; Routing Active" in response.text
    assert "Send Route Request" in response.text

    static_page = client.get("/static/index.html")
    assert static_page.status_code == 200


def test_health_reports_phase_nodes_and_tiered_adapters(client: TestClient) -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    data = response.json()
    assert data["active_phase"] == "Phase 1"
    assert data["status"] == "healthy"
    assert {node["node_id"] for node in data["registered_nodes"]} == {
        "node-alpha",
        "node-beta",
        "node-gamma",
    }
    assert {adapter["tier"] for adapter in data["adapters"]} == {
        "ml",
        "dl",
        "genai",
    }


def test_route_returns_full_decision_and_latency(client: TestClient) -> None:
    response = client.post(
        "/api/route",
        json={
            "prompt": "Please summarize the report.",
            "system_prefix": "You are a helpful assistant.",
            "preferred_tier": "dl",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["matched_prefix"] == "You are a helpful assistant."
    assert data["target_node"] in {"node-alpha", "node-beta", "node-gamma"}
    assert data["selected_tier"] == "dl"
    assert isinstance(data["cache_locality_hit"], bool)
    assert data["latency_ms"] >= 0
    assert data["timestamp"].endswith("+00:00")


def test_node_add_and_remove_update_ring_snapshot(client: TestClient) -> None:
    added = client.post(
        "/api/nodes/add",
        json={"node_id": "node-delta", "weight": 2},
    )

    assert added.status_code == 200
    assert "node-delta" in {node["node_id"] for node in added.json()["nodes"]}

    removed = client.delete("/api/nodes/node-delta")

    assert removed.status_code == 200
    assert "node-delta" not in {node["node_id"] for node in removed.json()["nodes"]}
    assert all(
        "node-delta" not in assignments
        for assignments in removed.json()["ring_assignments"].values()
    )


def test_prefix_add_and_delete_updates_trie(client: TestClient) -> None:
    added = client.post(
        "/api/prefixes/add",
        json={"prefix": "Custom tool route:", "selected_tier": "genai"},
    )

    assert added.status_code == 200
    assert "Custom tool route:" in {
        item["prefix"] for item in added.json()["trie_prefixes"]
    }

    deleted = client.request(
        "DELETE",
        "/api/prefixes",
        json={"prefix": "Custom tool route:"},
    )

    assert deleted.status_code == 200
    assert deleted.json()["deleted"]
    assert deleted.json()["complexity"] == "O(L)"
    assert "Custom tool route:" not in {
        item["prefix"] for item in deleted.json()["trie_prefixes"]
    }


def test_state_snapshot_contains_components_and_last_twenty_routes(
    client: TestClient,
) -> None:
    for index in range(23):
        response = client.post(
            "/api/route",
            json={
                "prompt": f"Question {index}",
                "system_prefix": "You are an ML assistant.",
                "preferred_tier": "auto",
            },
        )
        assert response.status_code == 200

    state = client.get("/api/state")

    assert state.status_code == 200
    data = state.json()
    assert {item["prefix"] for item in data["trie_prefixes"]}
    assert {node["node_id"] for node in data["hash_ring_nodes"]} == {
        "node-alpha",
        "node-beta",
        "node-gamma",
    }
    assert {adapter["tier"] for adapter in data["registered_adapters"]} == {
        "ml",
        "dl",
        "genai",
    }
    assert len(data["last_routing_decisions"]) == 20
    assert data["last_routing_decisions"][-1]["matched_prefix"] == (
        "You are an ML assistant."
    )
    assert data["last_routing_decisions"][-1]["timestamp"].endswith("+00:00")
