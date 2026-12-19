"""OpenAI-compatible chat-completion adapter for configurable providers.

Problem:
  Keep remote provider details behind ModelAdapter while preserving the same
  prompt contract used by local tiers.
Complexity:
  Encoding and parsing a request is O(B) time and space for B JSON bytes;
  network latency dominates inference time.
Product metrics:
  Replaceable endpoint and model settings support Adaptation Velocity, while
  explicit timeouts and normalized responses support reliable inference.

ASCII:
  [prompt + system prefix] -> [OpenAICompatibleAdapter] -> [chat/completions]
                                       |                         |
                                       +------ TaskResponse <----+
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any, Literal
from urllib.parse import urlsplit

import httpx

from core.registry.protocols import ModelAdapter, PluginMetadata, TaskResponse

ModelTier = Literal["genai"]


class OpenAICompatibleAdapter(ModelAdapter):
    """Send only supported chat fields to an OpenAI-compatible provider.

    Inputs are normalized into ``model`` and ``messages`` fields; unsupported
    options and message fields are never copied from caller payloads. Request
    timeouts are surfaced as ``TimeoutError`` so circuit breakers can react.
    """

    provider_name = "groq-live"
    default_api_base = "https://api.groq.com/openai/v1"
    default_model = "openai/gpt-oss-20b"
    _PLACEHOLDER_API_KEYS = frozenset({"gsk_your_actual_key_here"})

    def __init__(
        self,
        *,
        api_base: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        timeout_s: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        resolved_key = (
            os.getenv("CHRONOS_API_KEY", "") if api_key is None else api_key
        ).strip()
        if not resolved_key or resolved_key in self._PLACEHOLDER_API_KEYS:
            raise ValueError("A valid CHRONOS_API_KEY is required for live inference")

        resolved_base = (
            os.getenv("CHRONOS_API_BASE", self.default_api_base)
            if api_base is None
            else api_base
        ).strip()
        parsed_base = urlsplit(resolved_base)
        if parsed_base.scheme not in {"http", "https"} or not parsed_base.netloc:
            raise ValueError("CHRONOS_API_BASE must be an absolute HTTP or HTTPS URL")

        resolved_model = (
            os.getenv("CHRONOS_MODEL", self.default_model) if model is None else model
        ).strip()
        if not resolved_model:
            raise ValueError("CHRONOS_MODEL must be a non-empty string")
        if (
            not isinstance(timeout_s, (int, float))
            or isinstance(timeout_s, bool)
            or not math.isfinite(timeout_s)
            or timeout_s <= 0
        ):
            raise ValueError("timeout_s must be a finite positive number")

        self.api_base = resolved_base.rstrip("/")
        self.api_key = resolved_key
        self.model = resolved_model
        self.endpoint = f"{self.api_base}/chat/completions"
        self.timeout_s = float(timeout_s)
        self._transport = transport
        self.tier: ModelTier = "genai"
        self.metadata = PluginMetadata(
            name=self.provider_name,
            version="1.0",
            kind=self.tier,
        )
        self.capabilities = frozenset({"chat completion", "complex reasoning"})
        self.cost_per_1k_tokens = 0.02
        self.estimated_latency_ms = 250.0
        self.inference_count = 0

    @classmethod
    def from_environment(cls) -> OpenAICompatibleAdapter | None:
        """Create a live adapter when a non-placeholder key is configured."""
        api_key = os.getenv("CHRONOS_API_KEY", "").strip()
        if not api_key or api_key in cls._PLACEHOLDER_API_KEYS:
            return None
        return cls(api_key=api_key)

    async def predict(self, payload: Any) -> TaskResponse:
        """Submit a prompt and return a normalized task result."""
        prompt, system_prefix = self._normalize_payload(payload)
        messages: list[dict[str, str]] = []
        if system_prefix.strip():
            messages.append({"role": "system", "content": system_prefix})
        messages.append({"role": "user", "content": prompt})
        body = {"model": self.model, "messages": messages}

        async with httpx.AsyncClient(
            timeout=self.timeout_s,
            transport=self._transport,
        ) as client:
            try:
                response = await client.post(
                    self.endpoint,
                    headers={"Authorization": f"Bearer {self.api_key}"},
                    json=body,
                )
            except httpx.TimeoutException as exc:
                raise TimeoutError("GenAI provider request timed out") from exc
            except httpx.RequestError as exc:
                raise RuntimeError("Could not reach the configured GenAI provider") from exc

        if response.is_error:
            raise RuntimeError(
                f"OpenAI-compatible provider returned HTTP {response.status_code}"
            )
        try:
            response_body = response.json()
        except ValueError as exc:
            raise ValueError("OpenAI-compatible provider returned invalid JSON") from exc
        if not isinstance(response_body, Mapping):
            raise TypeError("OpenAI-compatible response must be a JSON object")

        choices = response_body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ValueError("OpenAI-compatible response contains no choices")
        choice = choices[0]
        if not isinstance(choice, Mapping):
            raise TypeError("OpenAI-compatible response choice must be an object")
        message = choice.get("message")
        if not isinstance(message, Mapping):
            raise ValueError("OpenAI-compatible response choice contains no message")
        output = message.get("content")
        if not isinstance(output, str):
            raise TypeError("OpenAI-compatible message content must be a string")

        self.inference_count += 1
        response_model = response_body.get("model")
        return TaskResponse(
            output=output,
            model=response_model if isinstance(response_model, str) else self.model,
            provider=self.provider_name,
        )

    async def infer(self, prompt: str, *, system_prefix: str = "") -> str:
        """Return response text for the tiered cascade contract."""
        response = await self.predict(
            {"prompt": prompt, "system_prefix": system_prefix}
        )
        return response.output

    def estimate_cost(self, prompt: str) -> float:
        """Estimate provider cost using the GenAI tier rate in O(P)."""
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        return len(prompt.split()) * self.cost_per_1k_tokens / 1000.0

    async def health_check(self) -> bool:
        """Report configured readiness without a billable network request."""
        return True

    @staticmethod
    def _normalize_payload(payload: Any) -> tuple[str, str]:
        if isinstance(payload, str):
            prompt = payload
            system_prefix = ""
        elif isinstance(payload, Mapping):
            prompt = payload.get("prompt")
            system_prefix = payload.get("system_prefix", "")
        else:
            raise TypeError("payload must be a prompt string or mapping")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not isinstance(system_prefix, str):
            raise ValueError("system_prefix must be a string")
        return prompt, system_prefix
