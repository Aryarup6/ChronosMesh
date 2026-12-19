from __future__ import annotations

import json

import httpx
import pytest

from core.registry.protocols import TaskResponse
from intelligence.adapters import GenAIAdapter
from intelligence.providers.openai_compat import OpenAICompatibleAdapter
from server.app import Phase1Runtime


@pytest.mark.asyncio
async def test_openai_compatible_adapter_sends_supported_fields_only() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers["Authorization"]
        captured["payload"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-20b",
                "choices": [{"message": {"content": "Live response"}}],
            },
        )

    adapter = OpenAICompatibleAdapter(
        api_base="https://api.groq.com/openai/v1/",
        api_key="test-key",
        model="openai/gpt-oss-20b",
        transport=httpx.MockTransport(handler),
    )
    result = await adapter.predict(
        {
            "prompt": "Explain the route.",
            "system_prefix": "Be concise.",
            "logprobs": True,
            "logit_bias": {"1": 1},
            "top_logprobs": 2,
            "messages": [{"role": "user", "content": "ignored", "name": "ignored"}],
        }
    )

    assert result == TaskResponse(
        output="Live response",
        model="openai/gpt-oss-20b",
        provider="groq-live",
    )
    assert captured == {
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "authorization": "Bearer test-key",
        "payload": {
            "model": "openai/gpt-oss-20b",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Explain the route."},
            ],
        },
    }


@pytest.mark.asyncio
async def test_openai_compatible_adapter_surfaces_request_timeouts() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("mock timeout", request=request)

    adapter = OpenAICompatibleAdapter(
        api_key="test-key",
        transport=httpx.MockTransport(timeout_handler),
    )

    with pytest.raises(TimeoutError, match="timed out"):
        await adapter.infer("Prompt")


@pytest.mark.asyncio
async def test_runtime_uses_simulated_adapter_when_api_key_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CHRONOS_API_KEY", raising=False)

    runtime = Phase1Runtime()
    genai_adapter = runtime.adapters["genai"]

    assert runtime.active_provider == "simulated"
    assert isinstance(genai_adapter._adapter, GenAIAdapter)
    assert await genai_adapter.infer("Offline prompt") == (
        "GenAI simulated response: Offline prompt"
    )


def test_runtime_registers_openai_compatible_adapter_when_key_is_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CHRONOS_API_BASE", "https://api.groq.com/openai/v1")
    monkeypatch.setenv("CHRONOS_API_KEY", "test-key")
    monkeypatch.setenv("CHRONOS_MODEL", "openai/gpt-oss-20b")

    runtime = Phase1Runtime()

    assert runtime.active_provider == "groq-live"
    assert runtime.adapters["genai"].metadata.name == "groq-live"
