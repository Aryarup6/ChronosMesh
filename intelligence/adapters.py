"""Dependency-free, replaceable adapters for the ML, DL, and GenAI tiers.

Problem:
  Keep orchestration independent of any hardcoded model, vendor, or endpoint.
Complexity:
  Adapter dispatch is O(1) through PluginRegistry. Cost estimation is O(P)
  for P prompt characters; LocalDLAdapter.embed is O(T + D) for T tokens and
  D embedding dimensions.
Product metrics:
  Tier-specific cost estimates support Cost Reduction; the local deterministic
  embedder supports semantic cache hits and lower TTFT without a network call.

ASCII:
  [PluginRegistry] -> [ClassicalML] | [LocalDL + hash embedding] | [GenAI]
                                               |
                                               +--> [TwoTierCache]
"""

from __future__ import annotations

import hashlib
import inspect
import math
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal, Protocol, runtime_checkable

from core.registry.protocols import ModelAdapter, PluginMetadata
from core.registry.registry import PluginRegistry

ModelTier = Literal["ml", "dl", "genai"]
BackendCallback = Callable[[str, str], str | Awaitable[str]]


@runtime_checkable
class TieredModelAdapter(ModelAdapter, Protocol):
    """Extended inference contract used by the Phase 2 cascade."""

    tier: ModelTier
    capabilities: frozenset[str]
    inference_count: int
    estimated_latency_ms: float

    async def infer(self, prompt: str, *, system_prefix: str = "") -> Any:
        ...

    def estimate_cost(self, prompt: str) -> float:
        ...

    async def health_check(self) -> bool:
        ...


@runtime_checkable
class EmbeddingAdapter(Protocol):
    """Strict contract for a replaceable deterministic text embedder."""

    def embed(self, text: str) -> Sequence[float]:
        ...


class _BaseTierAdapter:
    """Shared ModelAdapter surface and deterministic cost estimate."""

    def __init__(
        self,
        *,
        tier: ModelTier,
        name: str,
        capabilities: Sequence[str],
        cost_per_1k_tokens: float,
        estimated_latency_ms: float,
    ) -> None:
        self.tier = tier
        self.metadata = PluginMetadata(name=name, version="1.0", kind=tier)
        self.capabilities = frozenset(capabilities)
        self.cost_per_1k_tokens = cost_per_1k_tokens
        self.estimated_latency_ms = estimated_latency_ms
        self.inference_count = 0

    def estimate_cost(self, prompt: str) -> float:
        """Estimate USD from whitespace-token count in O(P)."""
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        token_count = len(prompt.split())
        return token_count * self.cost_per_1k_tokens / 1000.0

    async def health_check(self) -> bool:
        """Return local adapter readiness without contacting a provider."""
        return True

    async def predict(self, payload: Any) -> Any:
        """Adapt the legacy ModelAdapter payload API to the tiered infer API."""
        if isinstance(payload, str):
            return await self.infer(payload)
        if isinstance(payload, Mapping):
            prompt = payload.get("prompt")
            system_prefix = payload.get("system_prefix", "")
            if not isinstance(prompt, str) or not isinstance(system_prefix, str):
                raise ValueError("payload prompt and system_prefix must be strings")
            return await self.infer(prompt, system_prefix=system_prefix)
        raise TypeError("payload must be a prompt string or a mapping")


class ClassicalMLAdapter(_BaseTierAdapter):
    """Very-low-cost adapter for simple classification and extraction tasks."""

    def __init__(self) -> None:
        super().__init__(
            tier="ml",
            name="classical-ml",
            capabilities=("classification", "simple extraction"),
            cost_per_1k_tokens=0.0002,
            estimated_latency_ms=3.0,
        )

    async def infer(self, prompt: str, *, system_prefix: str = "") -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        self.inference_count += 1
        normalized = f"{system_prefix}\n{prompt}".casefold()
        if "classif" in normalized:
            return f"ML classification result: {prompt.strip()}"
        if "extract" in normalized:
            return f"ML extraction result: {prompt.strip()}"
        return f"ML response: {prompt.strip()}"


class LocalDLAdapter(_BaseTierAdapter):
    """Local mid-tier adapter with a deterministic hash-based TF-IDF vector."""

    _TOKEN_PATTERN = re.compile(r"[a-z0-9_]+", re.IGNORECASE)

    def __init__(
        self,
        *,
        dimensions: int = 96,
        idf_weights: Mapping[str, float] | None = None,
    ) -> None:
        if not isinstance(dimensions, int) or isinstance(dimensions, bool) or dimensions <= 0:
            raise ValueError("dimensions must be a positive integer")
        super().__init__(
            tier="dl",
            name="local-dl",
            capabilities=("local inference", "hash-tfidf embeddings"),
            cost_per_1k_tokens=0.002,
            estimated_latency_ms=25.0,
        )
        self.dimensions = dimensions
        self.idf_weights = dict(idf_weights or {})
        if any(not math.isfinite(float(value)) or float(value) < 0 for value in self.idf_weights.values()):
            raise ValueError("idf weights must be finite and non-negative")

    def embed(self, text: str) -> list[float]:
        """Create a stable normalized hashed TF-IDF vector; O(T + D)."""
        if not isinstance(text, str):
            raise ValueError("text must be a string")
        tokens = self._TOKEN_PATTERN.findall(text.casefold())
        counts = Counter(tokens)
        vector = [0.0] * self.dimensions
        for token, count in counts.items():
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            tf = 1.0 + math.log(count)
            idf = float(self.idf_weights.get(token, 1.0))
            vector[index] += sign * tf * idf

        norm = math.sqrt(math.fsum(value * value for value in vector))
        if norm:
            return [value / norm for value in vector]
        return vector

    async def infer(self, prompt: str, *, system_prefix: str = "") -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        self.inference_count += 1
        context_tokens = len(f"{system_prefix} {prompt}".split())
        return f"DL response ({context_tokens} context tokens): {prompt.strip()}"


class GenAIAdapter(_BaseTierAdapter):
    """Frontier-tier simulation or adapter for a pluggable backend callback.

    The simulation is O(P) for P prompt characters and O(P) response space.
    Real providers belong in replaceable implementations such as
    ``OpenAICompatibleAdapter`` so cost and latency tuning never leaks into
    shared routing logic.

    ASCII:
      [Prompt] -> [GenAIAdapter] -> [Callback backend]
                       |
                       +--> [Simulated response when callback is absent]
    """

    def __init__(self, backend: BackendCallback | None = None) -> None:
        super().__init__(
            tier="genai",
            name="genai",
            capabilities=("complex reasoning", "generation"),
            cost_per_1k_tokens=0.02,
            estimated_latency_ms=250.0,
        )
        self.backend = backend

    async def infer(self, prompt: str, *, system_prefix: str = "") -> str:
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not isinstance(system_prefix, str):
            raise ValueError("system_prefix must be a string")
        self.inference_count += 1
        if self.backend is None:
            return f"GenAI simulated response: {prompt.strip()}"

        result = self.backend(prompt, system_prefix)
        if inspect.isawaitable(result):
            result = await result
        if not isinstance(result, str):
            raise TypeError("GenAI backend must return a string")
        return result


def register_default_adapters(
    registry: PluginRegistry,
    *,
    genai_backend: BackendCallback | None = None,
) -> dict[ModelTier, TieredModelAdapter]:
    """Register replaceable built-in tier adapters under their tier names."""
    adapters: dict[ModelTier, TieredModelAdapter] = {
        "ml": ClassicalMLAdapter(),
        "dl": LocalDLAdapter(),
        "genai": GenAIAdapter(backend=genai_backend),
    }
    for tier, adapter in adapters.items():
        registry.register("model", tier, adapter)
    return adapters
