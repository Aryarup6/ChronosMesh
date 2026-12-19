from __future__ import annotations

import pytest

from core.registry.registry import PluginRegistry
from intelligence.adapters import (
    GenAIAdapter,
    LocalDLAdapter,
    register_default_adapters,
)


def test_local_dl_embedding_is_deterministic_and_normalized() -> None:
    adapter = LocalDLAdapter(dimensions=48)

    first = adapter.embed("Cache repeated prompts with a local vector.")
    second = adapter.embed("Cache repeated prompts with a local vector.")

    assert first == second
    assert len(first) == 48
    assert sum(value * value for value in first) == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_genai_adapter_invokes_optional_async_backend() -> None:
    calls: list[tuple[str, str]] = []

    async def backend(prompt: str, system_prefix: str) -> str:
        calls.append((prompt, system_prefix))
        return "backend response"

    adapter = GenAIAdapter(backend=backend)
    result = await adapter.infer("Explain this.", system_prefix="Be concise.")

    assert result == "backend response"
    assert calls == [("Explain this.", "Be concise.")]
    assert adapter.inference_count == 1


@pytest.mark.asyncio
async def test_genai_adapter_uses_simulated_response_without_backend() -> None:
    adapter = GenAIAdapter()

    assert adapter.backend is None
    assert await adapter.infer("Test prompt") == "GenAI simulated response: Test prompt"


@pytest.mark.asyncio
async def test_default_adapters_are_registered_by_tier() -> None:
    registry = PluginRegistry()
    adapters = register_default_adapters(registry)

    assert set(adapters) == {"ml", "dl", "genai"}
    for tier, adapter in adapters.items():
        assert registry.get("model", tier) is adapter
        assert await adapter.health_check()

    assert adapters["ml"].estimate_cost("short prompt") < adapters[
        "dl"
    ].estimate_cost("short prompt")
    assert adapters["dl"].estimate_cost("short prompt") < adapters[
        "genai"
    ].estimate_cost("short prompt")
    assert adapters["ml"].estimated_latency_ms < adapters["dl"].estimated_latency_ms
    assert adapters["dl"].estimated_latency_ms < adapters["genai"].estimated_latency_ms
