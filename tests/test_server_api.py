from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from server.app import create_app


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(create_app(use_configured_genai=False)) as test_client:
        yield test_client


def test_dashboard_and_static_page_are_served(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Phase 1: Complete" in response.text
    assert "Send Route Request" in response.text
    assert "Phase 2: Complete" in response.text
    assert "Phase 3: Resilience &amp; Observability Complete" in response.text
    assert "Phase 4: Self-Evolution Active" in response.text
    assert "Phase 2 Cascading &amp; Cost Savings Panel" in response.text
    assert "P50 Latency" in response.text
    assert "P95 Latency" in response.text
    assert "P99 Latency" in response.text
    assert "Error Rate" in response.text
    assert "Circuit Breaker Matrix" in response.text
    assert "Simulate Failure / Restore" in response.text
    assert "MODEL LATENCY EST." in response.text
    assert "Run Cascading Inference" in response.text
    assert "Cache Hit Ratio" in response.text
    assert "Phase 4 Self-Evolution &amp; Shadow Mode Panel" in response.text
    assert "Run Shadow Benchmark" in response.text
    assert "Pareto Verdict" in response.text
    assert "id=\"providerBadge\"" in response.text

    static_page = client.get("/static/index.html")
    assert static_page.status_code == 200


def test_health_reports_phase_nodes_and_tiered_adapters(client: TestClient) -> None:
    response = client.get("/api/health")

    assert response.status_code == 200
    data = response.json()
    assert data["active_phase"] == "Phase 3"
    assert data["phase_status"] == "active"
    assert data["active_provider"] == "simulated"
    assert data["completed_phases"] == ["Phase 1", "Phase 2"]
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


def test_phase2_cascade_endpoint_reports_cache_and_cost_metrics(
    client: TestClient,
) -> None:
    request = {
        "prompt": "What is 2 + 2?",
        "system_prefix": "You are a helpful assistant.",
    }

    first = client.post("/api/cascade", json=request)
    second = client.post("/api/cascade", json=request)

    assert first.status_code == 200
    assert first.json()["cache"]["tier"] == "miss"
    assert first.json()["selected_tier"] == "ml"
    assert first.json()["estimated_model_latency_ms"] == 3.0
    assert first.json()["estimated_cost_usd"] < first.json()[
        "baseline_frontier_cost_usd"
    ]
    assert second.status_code == 200
    assert second.json()["cache"]["tier"] == "exact"
    assert second.json()["estimated_cost_usd"] == 0.0
    assert second.json()["estimated_model_latency_ms"] == 0.0
    assert second.json()["savings_usd"] > 0.0

    phase2_state = client.get("/api/phase2/state")
    assert phase2_state.status_code == 200
    assert phase2_state.json()["status"] == "active"
    assert phase2_state.json()["metrics"]["exact_hits"] == 1
    assert phase2_state.json()["metrics"]["misses"] == 1
    assert phase2_state.json()["metrics"]["savings_usd"] == (
        first.json()["savings_usd"] + second.json()["savings_usd"]
    )


def test_infer_endpoint_honors_preferred_tier_and_returns_full_result(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/infer",
        json={
            "prompt": "What is 2 + 2?",
            "system_prefix": "You are a helpful assistant.",
            "preferred_tier": "dl",
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["cache_tier"] == "miss"
    assert data["selected_tier"] == "dl"
    assert data["target_node"] in {"node-alpha", "node-beta", "node-gamma"}
    assert 0.0 <= data["complexity_score"] <= 1.0
    assert "Explicit preference starts at DL" in data["rationale"]
    assert data["response_text"].startswith("DL response")
    assert data["cost_usd"] > 0.0
    assert data["savings_usd"] > 0.0
    assert data["latency_ms"] >= 0.0
    assert data["tier_path"] == ["DL Tier"]


def test_cache_clear_resets_cache_stats_and_state_reports_phase2_totals(
    client: TestClient,
) -> None:
    request = {
        "prompt": "Extract the date from this note.",
        "system_prefix": "You are a helpful assistant.",
        "preferred_tier": "auto",
    }
    assert client.post("/api/infer", json=request).status_code == 200
    assert client.post("/api/infer", json=request).json()["cache_tier"] == "exact"

    before_clear = client.get("/api/state").json()
    assert before_clear["cache_stats"]["exact_hits"] == 1
    assert before_clear["cache_stats"]["misses"] == 1
    assert before_clear["tier_distribution"]["ml"] == 1
    assert before_clear["total_requests"] == 2
    assert before_clear["total_cost_usd"] > 0.0
    assert before_clear["total_savings_usd"] > 0.0

    cleared = client.post("/api/cache/clear")
    assert cleared.status_code == 200
    assert cleared.json()["cleared"]
    assert cleared.json()["cache_size"] == 0
    assert cleared.json()["semantic_size"] == 0
    assert cleared.json()["cache_stats"] == {
        "exact_hits": 0,
        "semantic_hits": 0,
        "misses": 0,
        "hit_ratio": 0.0,
    }

    after_clear = client.get("/api/state").json()
    assert after_clear["cache_stats"]["hit_ratio"] == 0.0
    assert after_clear["tier_distribution"] == before_clear["tier_distribution"]
    assert after_clear["total_cost_usd"] == before_clear["total_cost_usd"]
    assert after_clear["total_savings_usd"] == before_clear["total_savings_usd"]
    assert client.post("/api/infer", json=request).json()["cache_tier"] == "miss"


def test_phase3_metrics_snapshot_and_prometheus_endpoint(client: TestClient) -> None:
    response = client.post(
        "/api/infer",
        json={
            "prompt": "What is 2 + 2?",
            "system_prefix": "You are a helpful assistant.",
        },
    )
    assert response.status_code == 200

    metrics_response = client.get("/api/metrics")
    assert metrics_response.status_code == 200
    metrics = metrics_response.json()
    assert metrics["requests_by_tier"]["ml"] == 1
    assert metrics["cache_requests_by_tier"]["miss"] == 1
    assert metrics["latency_sample_count"] == 1
    assert metrics["p95_ms"] >= 0.0
    assert metrics["ttft_p95_ms"] >= 0.0
    assert {item["state"] for item in metrics["circuit_breakers"].values()} == {
        "closed"
    }

    state = client.get("/api/state").json()
    assert state["observability_metrics"]["requests_by_tier"]["ml"] == 1

    prometheus = client.get("/metrics")
    assert prometheus.status_code == 200
    assert "text/plain" in prometheus.headers["content-type"]
    assert "# TYPE chronos_requests_total counter" in prometheus.text
    assert 'chronos_requests_total{tier="ml"} 1' in prometheus.text
    assert "# TYPE chronos_latency_ms gauge" in prometheus.text
    assert "chronos_savings_usd_total" in prometheus.text


def test_observability_endpoint_reports_percentiles_error_rate_and_breakers(
    client: TestClient,
) -> None:
    response = client.get("/api/observability")

    assert response.status_code == 200
    data = response.json()
    assert data["p50_ms"] == 0.0
    assert data["p95_ms"] == 0.0
    assert data["p99_ms"] == 0.0
    assert data["error_rate"] == 0.0
    assert data["error_rate_pct"] == 0.0
    assert {
        tier: breaker["state"]
        for tier, breaker in data["adapters"].items()
    } == {
        "ml": "CLOSED",
        "dl": "CLOSED",
        "genai": "CLOSED",
    }
    assert all(
        breaker["failure_count"] == 0
        and breaker["cooldown_remaining_s"] == 0.0
        for breaker in data["adapters"].values()
    )


def test_chaos_failure_opens_breaker_falls_back_and_can_be_restored(
    client: TestClient,
) -> None:
    toggled = client.post(
        "/api/chaos/toggle-failure",
        json={"adapter_tier": "ml", "fail": True},
    )

    assert toggled.status_code == 200
    assert toggled.json()["failure_simulated"]

    inference = client.post(
        "/api/infer",
        json={
            "prompt": "Unique outage verification request",
            "system_prefix": "You are a helpful assistant.",
            "preferred_tier": "ml",
        },
    )

    assert inference.status_code == 200
    assert inference.json()["selected_tier"] == "dl"
    assert inference.json()["tier_path"] == ["ML Tier", "DL Tier"]

    observability = client.get("/api/observability").json()
    assert observability["adapters"]["ml"]["state"] == "OPEN"
    assert observability["adapters"]["ml"]["failure_count"] == 1
    assert observability["adapters"]["ml"]["cooldown_remaining_s"] > 0.0
    assert observability["error_rate"] > 0.0
    assert observability["adapter_attempt_count"] == 2

    restored = client.post(
        "/api/chaos/toggle-failure",
        json={"adapter_tier": "ml", "fail": False},
    )
    assert restored.status_code == 200
    assert not restored.json()["failure_simulated"]
    assert client.get("/api/observability").json()["adapters"]["ml"][
        "failure_simulated"
    ] is False


def test_chaos_toggle_rejects_unknown_adapter_tier(client: TestClient) -> None:
    response = client.post(
        "/api/chaos/toggle-failure",
        json={"adapter_tier": "unknown", "fail": True},
    )

    assert response.status_code == 422


def test_evolution_candidates_lists_champion_and_mock_replacements(
    client: TestClient,
) -> None:
    response = client.get("/api/evolution/candidates")

    assert response.status_code == 200
    data = response.json()
    assert data["champion"]["tier"] == "genai"
    assert data["champion"]["name"]
    assert {
        candidate["candidate_id"] for candidate in data["candidates"]
    } == {"quantized-dl-v2", "fast-genai-v2"}
    quantized = next(
        candidate
        for candidate in data["candidates"]
        if candidate["candidate_id"] == "quantized-dl-v2"
    )
    assert quantized["tier"] == "dl"
    assert quantized["cost_per_1k_tokens"] < data["champion"]["cost_per_1k_tokens"]


def test_evolution_benchmark_returns_full_pareto_winner_comparison(
    client: TestClient,
) -> None:
    before = client.get("/api/state").json()
    response = client.post(
        "/api/evolution/benchmark",
        json={"candidate_id": "fast-genai-v2"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["verdict"] == "pareto_winner"
    assert data["champion"]["name"]
    assert data["candidate"]["name"] == "Fast GenAI Candidate v2"
    assert data["candidate"]["accuracy_score"] == 1.0
    assert data["candidate"]["avg_latency_ms"] < data["champion"]["avg_latency_ms"]
    assert data["candidate"]["cost_per_1k_tokens"] < (
        data["champion"]["cost_per_1k_tokens"]
    )
    assert data["deltas"]["cost_pct"] < 0.0
    assert data["deltas"]["latency_pct"] < 0.0
    assert data["deltas"]["accuracy_pct"] == 0.0
    assert "pareto_winner" in data["markdown_row"]
    after = client.get("/api/state").json()
    for key in (
        "cache_stats",
        "tier_distribution",
        "total_requests",
        "total_cost_usd",
        "total_savings_usd",
        "last_routing_decisions",
    ):
        assert after[key] == before[key]


def test_evolution_benchmark_identifies_quantized_candidate_trade_off(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/evolution/benchmark",
        json={"candidate_id": "quantized-dl-v2"},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["verdict"] == "trade_off"
    assert data["candidate"]["tier"] == "dl"
    assert data["candidate"]["accuracy_score"] == pytest.approx(2 / 3)
    assert data["deltas"]["cost_pct"] < 0.0
    assert data["deltas"]["latency_pct"] < 0.0
    assert data["deltas"]["accuracy_pct"] < 0.0


def test_evolution_benchmark_rejects_unknown_candidate(client: TestClient) -> None:
    response = client.post(
        "/api/evolution/benchmark",
        json={"candidate_id": "missing-model"},
    )

    assert response.status_code == 404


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
