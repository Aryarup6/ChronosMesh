from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pytest

from core.dsa.consistent_hash_ring import ConsistentHashRing
from core.dsa.trie import RadixTrie
from core.dsa.two_tier_cache import TwoTierCache
from core.registry.registry import PluginRegistry
from core.router.prefix_router import PrefixRouter
from intelligence.adapters import (
    ClassicalMLAdapter,
    register_default_adapters,
)
from intelligence.ml_tier.complexity_router import ComplexityRouter
from core.router.cascading_engine import CascadingEngine


def build_engine(
    *,
    embedder: Any = None,
) -> tuple[CascadingEngine, PluginRegistry, dict[str, Any]]:
    registry = PluginRegistry()
    adapters = register_default_adapters(registry)
    ring = ConsistentHashRing(vnodes=32)
    for node_id in ("worker-a", "worker-b", "worker-c"):
        ring.add_node(node_id)
    prefix_router = PrefixRouter(ring, registry, trie=RadixTrie())
    cache = TwoTierCache(max_size=32, semantic_capacity=32)
    selected_embedder = embedder or adapters["dl"].embed
    engine = CascadingEngine(
        cache=cache,
        complexity_router=ComplexityRouter(),
        prefix_router=prefix_router,
        registry=registry,
        embedder=selected_embedder,
    )
    return engine, registry, adapters


@pytest.mark.asyncio
async def test_exact_cache_hit_bypasses_model_inference() -> None:
    engine, _, adapters = build_engine()
    prompt = "What is 2 + 2?"

    first = await engine.execute(prompt, system_prefix="You are helpful.")
    inference_count = adapters["ml"].inference_count
    second = await engine.execute(
        "  WHAT is 2 + 2?  ",
        system_prefix="You are helpful.",
    )

    assert first.cache_lookup.tier == "miss"
    assert second.cache_lookup.hit
    assert second.cache_lookup.tier == "exact"
    assert second.output == first.output
    assert adapters["ml"].inference_count == inference_count
    assert second.estimated_cost_usd == 0.0
    assert second.estimated_model_latency_ms == 0.0
    assert second.savings_usd == pytest.approx(second.baseline_frontier_cost_usd)


@pytest.mark.asyncio
async def test_semantic_cache_hit_bypasses_model_inference() -> None:
    def embedder(text: str) -> Sequence[float]:
        if "variant" in text.casefold():
            return (0.99, 0.01)
        return (1.0, 0.0)

    engine, _, adapters = build_engine(embedder=embedder)
    first = await engine.execute("source question", system_prefix="system")
    inference_count = adapters["ml"].inference_count
    second = await engine.execute("variant question", system_prefix="system")

    assert second.cache_lookup.tier == "semantic"
    assert second.output == first.output
    assert adapters["ml"].inference_count == inference_count


@pytest.mark.asyncio
async def test_complexity_router_keeps_simple_and_medium_prompts_economical() -> None:
    engine, _, _ = build_engine()

    simple = await engine.execute("What is 2 + 2?", system_prefix="assistant")
    medium = await engine.execute(
        "Explain why caching helps, compare the trade-offs, and evaluate its limits.",
        system_prefix="assistant",
    )

    assert simple.selected_tier == "ml"
    assert medium.selected_tier == "dl"


@pytest.mark.asyncio
async def test_complex_prompt_escalates_to_genai() -> None:
    engine, _, _ = build_engine()
    prompt = (
        "Design a complete Python implementation, analyze edge cases, compare "
        "the trade-offs, prove its complexity step by step, derive failure "
        "scenarios, and explain the final architecture in detail."
    )

    result = await engine.execute(
        prompt,
        system_prefix=(
            "You are a rigorous systems architect. Follow every constraint, "
            "evaluate alternatives, and provide a careful explanation."
        ),
    )

    assert result.complexity_prediction is not None
    assert result.complexity_prediction.recommended_tier == "genai"
    assert result.selected_tier == "genai"


@pytest.mark.asyncio
async def test_cost_savings_accumulate_from_genai_frontier_baseline() -> None:
    engine, _, _ = build_engine()
    first = await engine.execute("Extract the date from this note.", "extract")
    second = await engine.execute(
        "What is 2 + 2?",
        "math",
    )

    expected_baseline = (
        first.baseline_frontier_cost_usd + second.baseline_frontier_cost_usd
    )
    expected_cost = first.estimated_cost_usd + second.estimated_cost_usd
    expected_savings = first.savings_usd + second.savings_usd

    assert engine.total_baseline_frontier_cost_usd == pytest.approx(expected_baseline)
    assert engine.total_estimated_cost_usd == pytest.approx(expected_cost)
    assert engine.total_savings_usd == pytest.approx(expected_savings)
    assert engine.total_savings_usd == pytest.approx(
        expected_baseline - expected_cost
    )


@pytest.mark.asyncio
async def test_failed_primary_adapter_falls_back_to_next_tier() -> None:
    engine, registry, _ = build_engine()

    class FailingMLAdapter(ClassicalMLAdapter):
        async def infer(self, prompt: str, *, system_prefix: str = "") -> str:
            raise RuntimeError(
                f"simulated adapter failure for {prompt!r} ({system_prefix!r})"
            )

    registry.register("model", "ml", FailingMLAdapter())
    result = await engine.execute("What is 2 + 2?", system_prefix="assistant")

    assert result.selected_tier == "dl"
    assert result.routing_decision is not None
    assert result.routing_decision.selected_tier == "dl"
