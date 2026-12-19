from __future__ import annotations

import pytest

from core.dsa.consistent_hash_ring import ConsistentHashRing
from core.dsa.trie import RadixTrie
from core.dsa.two_tier_cache import TwoTierCache
from core.registry.registry import PluginRegistry
from core.resilience.circuit_breaker import CircuitBreaker, CircuitState
from core.router.cascading_engine import CascadingEngine
from core.router.prefix_router import PrefixRouter
from intelligence.adapters import register_default_adapters
from intelligence.ml_tier.complexity_router import ComplexityRouter


@pytest.mark.parametrize(
    "recovery_timeout_s",
    [0, -1, True, float("nan"), float("inf")],
)
def test_breaker_rejects_non_finite_or_non_positive_recovery_timeout(
    recovery_timeout_s: float,
) -> None:
    with pytest.raises(ValueError, match="finite positive"):
        CircuitBreaker(recovery_timeout_s=recovery_timeout_s)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_breaker_opens_at_threshold_and_closes_after_half_open_success() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(
        "ml-adapter",
        failure_threshold=2,
        recovery_timeout_s=5.0,
        half_open_max_calls=1,
        clock=clock,
    )

    assert breaker.state is CircuitState.CLOSED
    assert breaker.allow_request()
    breaker.record_failure()
    assert breaker.state is CircuitState.CLOSED

    breaker.record_failure()
    assert breaker.state is CircuitState.OPEN
    assert not breaker.allow_request()

    clock.advance(5.0)
    assert breaker.allow_request()
    assert breaker.state is CircuitState.HALF_OPEN
    assert not breaker.allow_request()

    breaker.record_success()
    assert breaker.state is CircuitState.CLOSED
    assert breaker.failure_count == 0


def test_half_open_failure_reopens_and_starts_a_new_recovery_timeout() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(
        "dl-adapter",
        failure_threshold=1,
        recovery_timeout_s=3.0,
        clock=clock,
    )
    breaker.record_failure()
    clock.advance(3.0)
    assert breaker.allow_request()
    breaker.record_failure()

    assert breaker.state is CircuitState.OPEN
    assert not breaker.allow_request()
    clock.advance(3.0)
    assert breaker.allow_request()
    assert breaker.state is CircuitState.HALF_OPEN


@pytest.mark.asyncio
async def test_open_primary_breaker_falls_back_to_next_healthy_tier() -> None:
    registry = PluginRegistry()
    adapters = register_default_adapters(registry)
    ring = ConsistentHashRing(vnodes=32)
    ring.add_node("worker-a")
    ring.add_node("worker-b")
    router = PrefixRouter(ring, registry, trie=RadixTrie())
    embedder = adapters["dl"].embed
    engine = CascadingEngine(
        cache=TwoTierCache(),
        complexity_router=ComplexityRouter(),
        prefix_router=router,
        registry=registry,
        embedder=embedder,
        failure_threshold=1,
    )
    breaker = engine.circuit_breaker_for(adapters["ml"].metadata.name)
    breaker.record_failure()

    result = await engine.execute("What is 2 + 2?", system_prefix="assistant")

    assert result.selected_tier == "dl"
    assert result.attempted_tiers == ("ml", "dl")
    assert breaker.state is CircuitState.OPEN
    assert engine.metrics.snapshot()["error_counts"]["classical-ml"] == 1
