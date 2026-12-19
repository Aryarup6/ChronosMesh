from __future__ import annotations

import pytest

from core.observability.metrics import MetricsCollector


def test_metrics_track_tiers_cache_and_bounded_latency_percentiles() -> None:
    metrics = MetricsCollector(window_size=3)
    metrics.record_request(
        tier="ml",
        cache_tier="miss",
        latency_ms=1.0,
        ttft_ms=0.5,
        savings_usd=0.1,
    )
    metrics.record_request(
        tier="dl",
        cache_tier="exact",
        latency_ms=2.0,
        ttft_ms=1.0,
        savings_usd=0.2,
    )
    metrics.record_request(
        tier="genai",
        cache_tier="semantic",
        latency_ms=3.0,
        ttft_ms=1.5,
        savings_usd=0.3,
    )
    metrics.record_request(
        tier="ml",
        cache_tier="miss",
        latency_ms=4.0,
        ttft_ms=2.0,
        savings_usd=0.4,
    )

    snapshot = metrics.snapshot()

    assert snapshot["requests_by_tier"] == {"ml": 2, "dl": 1, "genai": 1}
    assert snapshot["cache_requests_by_tier"] == {
        "exact": 1,
        "semantic": 1,
        "miss": 2,
    }
    assert snapshot["latency_sample_count"] == 3
    assert snapshot["p50_ms"] == pytest.approx(3.0)
    assert snapshot["p95_ms"] == pytest.approx(3.9)
    assert snapshot["p99_ms"] == pytest.approx(3.98)
    assert snapshot["ttft_p95_ms"] == pytest.approx(1.95)
    assert snapshot["total_savings_usd"] == pytest.approx(1.0)


def test_metrics_track_adapter_errors_and_breaker_snapshots() -> None:
    metrics = MetricsCollector()
    metrics.record_error("genai", error_type="timeout")
    metrics.record_circuit_breaker(
        "genai",
        {"state": "open", "failure_count": 3, "half_open_calls": 0},
    )

    snapshot = metrics.snapshot()

    assert snapshot["error_counts"] == {"genai": 1}
    assert snapshot["circuit_breakers"]["genai"]["state"] == "open"


def test_prometheus_text_contains_counters_latency_and_breaker_state() -> None:
    metrics = MetricsCollector(window_size=8)
    metrics.record_request(
        tier="ml",
        cache_tier="exact",
        latency_ms=12.5,
        ttft_ms=4.0,
        savings_usd=0.25,
    )
    metrics.record_error("local-dl")
    metrics.record_circuit_breaker(
        "local-dl",
        {"state": "half_open", "failure_count": 2, "half_open_calls": 1},
    )

    exposition = metrics.to_prometheus()

    assert "# TYPE chronos_requests_total counter" in exposition
    assert 'chronos_requests_total{tier="ml"} 1' in exposition
    assert "# TYPE chronos_latency_ms gauge" in exposition
    assert 'chronos_latency_ms{quantile="p95"} 12.5' in exposition
    assert 'chronos_cache_hits_total{cache_tier="exact"} 1' in exposition
    assert "chronos_savings_usd_total 0.25" in exposition
    assert 'chronos_adapter_errors_total{adapter="local-dl"} 1' in exposition
    assert (
        'chronos_circuit_breaker_state{adapter="local-dl",state="half_open"} 1'
        in exposition
    )
