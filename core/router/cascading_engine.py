"""Cost-aware cache, complexity, routing, and inference orchestration.

Problem:
  Reduce repeated inference and avoid paying GenAI prices for every request.
Complexity:
  Cache lookup is O(P + N*D) for prompt length P and bounded vector scan N*D.
  Complexity scoring is O(P + S); ring placement is O(log M); fallback is
  O(T*N) registry checks in the worst case for T tiers and N workers.
Product metrics:
  Every successful request updates Cost Reduction totals; cache and tier
  bypasses reduce time-to-first-token, while adapter fallback supports
  Zero-Downtime Reliability.

ASCII:
  [Request] -> [Exact LRU -> Semantic cache] --hit--> [Cached answer]
                          | miss
                          v
               [ComplexityRouter] -> [PrefixRouter] -> [ModelAdapter]
                                            |              |
                                            +---- fallback-+
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from time import perf_counter_ns
from typing import Any, Literal

from core.dsa.two_tier_cache import CacheLookupResult, TwoTierCache
from core.observability.metrics import MetricsCollector
from core.registry.registry import PluginRegistry
from core.resilience.circuit_breaker import (
    CircuitBreaker,
    CircuitBreakerOpenError,
)
from core.router.prefix_router import (
    PrefixRouter,
    RoutingDecision,
    RoutingError,
)
from intelligence.adapters import ModelTier, TieredModelAdapter
from intelligence.ml_tier.complexity_router import (
    ComplexityRouter,
    RoutingPrediction,
)

InferencePreference = Literal["auto", "ml", "dl", "genai"]


class CascadingError(RuntimeError):
    """Raised when no registered tier adapter can successfully infer."""


@dataclass(frozen=True, slots=True)
class _CachedExecution:
    output: Any
    complexity_prediction: RoutingPrediction
    routing_decision: RoutingDecision
    rationale: str


@dataclass(frozen=True, slots=True)
class CascadingResult:
    """One inference result with routing, cache, timing, and cost details."""

    output: Any
    cache_lookup: CacheLookupResult
    complexity_prediction: RoutingPrediction | None
    routing_decision: RoutingDecision | None
    rationale: str
    attempted_tiers: tuple[ModelTier, ...]
    estimated_cost_usd: float
    baseline_frontier_cost_usd: float
    savings_usd: float
    estimated_model_latency_ms: float
    latency_ms: float

    @property
    def selected_tier(self) -> ModelTier | None:
        """Tier that produced the response, or the cached result's tier."""
        if self.routing_decision is not None:
            tier = self.routing_decision.selected_tier
            if tier in {"ml", "dl", "genai"}:
                return tier
        if self.complexity_prediction is not None:
            return self.complexity_prediction.recommended_tier
        return None

    @property
    def target_node(self) -> str | None:
        """Worker that produced or originally cached the response."""
        if self.routing_decision is None:
            return None
        return self.routing_decision.target_node


class CascadingEngine:
    """Run cache-first inference with cost-aware tier choice and failover."""

    _TIER_ORDER: tuple[ModelTier, ...] = ("ml", "dl", "genai")

    def __init__(
        self,
        *,
        cache: TwoTierCache,
        complexity_router: ComplexityRouter,
        prefix_router: PrefixRouter,
        registry: PluginRegistry,
        embedder: Callable[[str], Sequence[float]],
        metrics_collector: MetricsCollector | None = None,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
        half_open_max_calls: int = 1,
    ) -> None:
        self.cache = cache
        self.complexity_router = complexity_router
        self.prefix_router = prefix_router
        self.registry = registry
        self.embedder = embedder
        self.metrics = metrics_collector or MetricsCollector()
        self._failure_threshold = failure_threshold
        self._recovery_timeout_s = recovery_timeout_s
        self._half_open_max_calls = half_open_max_calls
        self._circuit_breakers: dict[str, CircuitBreaker] = {}
        self.total_estimated_cost_usd = 0.0
        self.total_baseline_frontier_cost_usd = 0.0
        self.total_savings_usd = 0.0
        self.successful_requests = 0
        self.tier_distribution: dict[ModelTier, int] = {
            "ml": 0,
            "dl": 0,
            "genai": 0,
        }
        self.last_result: CascadingResult | None = None
        for plugin in registry.list_plugins("model"):
            if isinstance(plugin, TieredModelAdapter):
                self.circuit_breaker_for(plugin.metadata.name)

    async def execute(
        self,
        prompt: str,
        system_prefix: str = "",
        preferred_tier: InferencePreference = "auto",
    ) -> CascadingResult:
        """Run one request, caching successful output and accumulating savings."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not isinstance(system_prefix, str):
            raise ValueError("system_prefix must be a string")
        if preferred_tier not in {"auto", *self._TIER_ORDER}:
            raise ValueError("preferred_tier must be auto, ml, dl, or genai")

        started = perf_counter_ns()
        complete_prompt = "\n".join(
            part for part in (system_prefix.strip(), prompt.strip()) if part
        )
        vector = self.embedder(complete_prompt)
        cache_lookup = self.cache.lookup(complete_prompt, vector)
        baseline_adapter = self._genai_adapter()
        baseline_cost = baseline_adapter.estimate_cost(complete_prompt)

        if cache_lookup.hit:
            cached = cache_lookup.value
            if not isinstance(cached, _CachedExecution):
                raise CascadingError("Cached inference entry has an invalid shape")
            result = CascadingResult(
                output=cached.output,
                cache_lookup=cache_lookup,
                complexity_prediction=cached.complexity_prediction,
                routing_decision=cached.routing_decision,
                rationale=cached.rationale,
                attempted_tiers=(),
                estimated_cost_usd=0.0,
                baseline_frontier_cost_usd=baseline_cost,
                savings_usd=baseline_cost,
                estimated_model_latency_ms=0.0,
                latency_ms=self._elapsed_ms(started),
            )
            self._record_success(result)
            return result

        prediction = self.complexity_router.predict(prompt, system_prefix)
        primary_tier: ModelTier
        if preferred_tier == "auto":
            primary_tier = prediction.recommended_tier
            rationale = prediction.rationale
        else:
            primary_tier = preferred_tier
            rationale = (
                f"{prediction.rationale} Explicit preference starts at "
                f"{preferred_tier.upper()}."
            )
        prefix = system_prefix.strip() or "default"
        self.prefix_router.register_route(prefix, primary_tier)
        routing_text = f"{prefix}\n{prompt}"
        chosen: tuple[Any, TieredModelAdapter, RoutingDecision] | None = None
        last_error: Exception | None = None
        attempted_adapters: set[int] = set()
        attempted_tiers: list[ModelTier] = []

        for tier in self._fallback_tiers(primary_tier):
            excluded_nodes: set[str] = set()
            for _ in range(self.prefix_router.ring.node_count):
                try:
                    decision = self.prefix_router.route(
                        routing_text,
                        selected_tier=tier,
                        excluded_nodes=excluded_nodes,
                    )
                    adapter = self.prefix_router.resolve_adapter(decision)
                except RoutingError as exc:
                    last_error = exc
                    break

                excluded_nodes.add(decision.target_node)
                if not isinstance(adapter, TieredModelAdapter):
                    last_error = TypeError(
                        f"Adapter for tier {tier!r} does not implement "
                        "the Phase 2 inference contract"
                    )
                    continue
                if id(adapter) in attempted_adapters:
                    continue
                attempted_adapters.add(id(adapter))
                if tier not in attempted_tiers:
                    attempted_tiers.append(tier)
                breaker = self.circuit_breaker_for(adapter.metadata.name)
                if not breaker.allow_request():
                    error = CircuitBreakerOpenError(adapter.metadata.name)
                    last_error = error
                    self.metrics.record_error(
                        adapter.metadata.name,
                        error_type="circuit_open",
                    )
                    self.metrics.record_circuit_breaker(
                        adapter.metadata.name,
                        breaker.snapshot(),
                    )
                    continue

                try:
                    if not await adapter.health_check():
                        raise RuntimeError(
                            f"Adapter {adapter.metadata.name!r} is unhealthy"
                        )
                    output = await adapter.infer(
                        prompt,
                        system_prefix=system_prefix,
                    )
                except Exception as exc:
                    breaker.record_failure()
                    self.metrics.record_error(
                        adapter.metadata.name,
                        error_type=type(exc).__name__,
                    )
                    self.metrics.record_circuit_breaker(
                        adapter.metadata.name,
                        breaker.snapshot(),
                    )
                    last_error = exc
                    continue

                breaker.record_success()
                self.metrics.record_circuit_breaker(
                    adapter.metadata.name,
                    breaker.snapshot(),
                )
                chosen = (output, adapter, decision)
                break
            if chosen is not None:
                break

        if chosen is None:
            raise CascadingError(
                "No healthy model adapter succeeded for the request"
            ) from last_error

        output, adapter, decision = chosen
        estimated_cost = adapter.estimate_cost(complete_prompt)
        result = CascadingResult(
            output=output,
            cache_lookup=cache_lookup,
            complexity_prediction=prediction,
            routing_decision=decision,
            rationale=rationale,
            attempted_tiers=tuple(attempted_tiers),
            estimated_cost_usd=estimated_cost,
            baseline_frontier_cost_usd=baseline_cost,
            savings_usd=baseline_cost - estimated_cost,
            estimated_model_latency_ms=adapter.estimated_latency_ms,
            latency_ms=self._elapsed_ms(started),
        )
        self.cache.put(
            complete_prompt,
            _CachedExecution(
                output=output,
                complexity_prediction=prediction,
                routing_decision=decision,
                rationale=rationale,
            ),
            vector,
        )
        self._record_success(result)
        return result

    def metrics_snapshot(self) -> dict[str, Any]:
        """Return cumulative request and cost metrics for the live dashboard."""
        return {
            "successful_requests": self.successful_requests,
            "exact_hits": self.cache.exact_hits,
            "semantic_hits": self.cache.semantic_hits,
            "misses": self.cache.misses,
            "hit_ratio": self.cache.hit_ratio,
            "estimated_cost_usd": self.total_estimated_cost_usd,
            "baseline_frontier_cost_usd": self.total_baseline_frontier_cost_usd,
            "savings_usd": self.total_savings_usd,
            "tier_distribution": self.tier_distribution.copy(),
        }

    def circuit_breaker_for(self, adapter_id: str) -> CircuitBreaker:
        """Return the adapter's configured breaker, creating it once if needed."""
        if not adapter_id:
            raise ValueError("adapter_id is required")
        breaker = self._circuit_breakers.get(adapter_id)
        if breaker is None:
            breaker = CircuitBreaker(
                adapter_id,
                failure_threshold=self._failure_threshold,
                recovery_timeout_s=self._recovery_timeout_s,
                half_open_max_calls=self._half_open_max_calls,
            )
            self._circuit_breakers[adapter_id] = breaker
            self.metrics.record_circuit_breaker(adapter_id, breaker.snapshot())
        return breaker

    def _genai_adapter(self) -> TieredModelAdapter:
        adapter = self.registry.get("model", "genai")
        if not isinstance(adapter, TieredModelAdapter) or adapter.tier != "genai":
            raise CascadingError(
                "A GenAI adapter is required to calculate frontier baseline cost"
            )
        return adapter

    @classmethod
    def _fallback_tiers(cls, preferred: ModelTier) -> tuple[ModelTier, ...]:
        index = cls._TIER_ORDER.index(preferred)
        higher = cls._TIER_ORDER[index + 1 :]
        lower = tuple(reversed(cls._TIER_ORDER[:index]))
        return (preferred, *higher, *lower)

    def _record_success(self, result: CascadingResult) -> None:
        self.successful_requests += 1
        tier = result.selected_tier
        if tier is None:
            raise RuntimeError("Successful result is missing its selected tier")
        if not result.cache_lookup.hit:
            self.tier_distribution[tier] += 1
        self.metrics.record_request(
            tier=tier,
            cache_tier=result.cache_lookup.tier,
            latency_ms=result.latency_ms,
            ttft_ms=result.estimated_model_latency_ms,
            savings_usd=result.savings_usd,
        )
        self.total_estimated_cost_usd += result.estimated_cost_usd
        self.total_baseline_frontier_cost_usd += (
            result.baseline_frontier_cost_usd
        )
        self.total_savings_usd += result.savings_usd
        self.last_result = result

    @staticmethod
    def _elapsed_ms(started: int) -> float:
        return round((perf_counter_ns() - started) / 1_000_000, 3)
