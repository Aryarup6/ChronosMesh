"""Live API for inspecting ChronosMesh routing, inference, and observability.

Problem:
  Make routing, tier selection, semantic caching, and inference costs
  observable through a small local server.
Complexity:
  Route requests delegate to PrefixRouter; node/prefix mutations use the
  underlying ring/trie complexities. State snapshots cost O(P + N + A + D)
  for P prefixes, N nodes, A adapters, and at most D=20 decisions.
Product metrics:
  The API makes Cost Reduction and Zero-Downtime Reliability behavior
  inspectable through routing affinity, tier selection, and worker failover.

ASCII:
  [HTTP request] -> [RadixTrie] -> [ConsistentHashRing] -> [PluginRegistry]
                                                        -> [ModelAdapter]
"""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv

from core.dsa.consistent_hash_ring import ConsistentHashRing
from core.dsa.trie import RadixTrie
from core.dsa.two_tier_cache import TwoTierCache
from core.registry.protocols import PluginMetadata
from core.registry.registry import PluginRegistry
from core.router.cascading_engine import CascadingEngine, CascadingError
from core.router.prefix_router import PrefixRouter, RoutingError, RoutingDecision
from intelligence.adapters import (
    ClassicalMLAdapter,
    EmbeddingAdapter,
    GenAIAdapter,
    LocalDLAdapter,
    TieredModelAdapter,
)
from intelligence.ml_tier.complexity_router import ComplexityRouter
from intelligence.evolution.evaluator import ModelCandidate, ParetoEvaluator
from intelligence.evolution.shadow_runner import (
    BenchmarkPrompt,
    BenchmarksLedger,
    ShadowRunner,
)
from intelligence.providers.openai_compat import OpenAICompatibleAdapter

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

AdapterTier = Literal["ml", "dl", "genai"]
PreferredTier = Literal["auto", "ml", "dl", "genai"]

DEFAULT_PREFIXES: dict[str, AdapterTier] = {
    "You are a helpful assistant.": "ml",
    "You are a deep learning assistant.": "dl",
    "You are a generative AI assistant.": "genai",
}


class RouteRequest(BaseModel):
    prompt: str = Field(min_length=1)
    system_prefix: str = Field(min_length=1)
    preferred_tier: PreferredTier = "auto"


class NodeAddRequest(BaseModel):
    node_id: str = Field(min_length=1)
    weight: int = Field(default=1, gt=0)


class PrefixAddRequest(BaseModel):
    prefix: str = Field(min_length=1)
    selected_tier: AdapterTier


class PrefixDeleteRequest(BaseModel):
    prefix: str = Field(min_length=1)


class InferRequest(BaseModel):
    prompt: str = Field(min_length=1)
    system_prefix: str = "You are a helpful assistant."
    preferred_tier: PreferredTier = "auto"


class ChaosToggleRequest(BaseModel):
    adapter_tier: AdapterTier
    fail: bool


class EvolutionBenchmarkRequest(BaseModel):
    candidate_id: str = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class Worker:
    node_id: str
    weight: int


class _FailureInjectingAdapter:
    """Keep the adapter contract while simulating health-check failures."""

    def __init__(self, adapter: TieredModelAdapter) -> None:
        self._adapter = adapter
        self.failure_simulated = False

    @property
    def metadata(self) -> PluginMetadata:
        return self._adapter.metadata

    @property
    def tier(self) -> AdapterTier:
        return self._adapter.tier

    @property
    def capabilities(self) -> frozenset[str]:
        return self._adapter.capabilities

    @property
    def inference_count(self) -> int:
        return self._adapter.inference_count

    @property
    def estimated_latency_ms(self) -> float:
        return self._adapter.estimated_latency_ms

    async def infer(self, prompt: str, *, system_prefix: str = "") -> Any:
        if self.failure_simulated:
            raise RuntimeError(f"Simulated {self.tier} adapter failure")
        return await self._adapter.infer(prompt, system_prefix=system_prefix)

    def estimate_cost(self, prompt: str) -> float:
        return self._adapter.estimate_cost(prompt)

    async def health_check(self) -> bool:
        return (
            not self.failure_simulated
            and await self._adapter.health_check()
        )

    async def predict(self, payload: Any) -> Any:
        if self.failure_simulated:
            raise RuntimeError(f"Simulated {self.tier} adapter failure")
        return await self._adapter.predict(payload)

    def embed(self, text: str) -> list[float]:
        if not isinstance(self._adapter, EmbeddingAdapter):
            raise TypeError(f"The {self.tier} adapter does not provide embeddings")
        return list(self._adapter.embed(text))


class _EvolutionBenchmarkAdapter:
    """Deterministic benchmark mock with O(W) isolated CPU work per prompt.

    The adjustable work factor creates a locally measurable latency contrast
    for the dashboard while keeping shadow runs independent of live routing.
    """

    def __init__(self, outputs: dict[str, str], work_factor: int) -> None:
        self._outputs = outputs
        self._work_factor = work_factor

    async def infer(self, prompt: str, *, system_prefix: str = "") -> str:
        digest = hashlib.sha256(f"{system_prefix}\n{prompt}".encode()).digest()
        for _ in range(self._work_factor):
            digest = hashlib.sha256(digest).digest()
        return self._outputs.get(prompt, "")


class Phase1Runtime:
    """Own the in-memory routing and inference structures used by the API."""

    def __init__(self, *, use_configured_genai: bool = True) -> None:
        self.trie = RadixTrie()
        self.ring = ConsistentHashRing()
        self.registry = PluginRegistry()
        self.router = PrefixRouter(self.ring, self.registry, trie=self.trie)
        self.workers: dict[str, Worker] = {}
        self.adapters: dict[str, _FailureInjectingAdapter] = {}
        self.prefixes: dict[str, AdapterTier] = {}
        self.last_routing_decisions: deque[dict[str, Any]] = deque(maxlen=20)
        self.last_cascade_decisions: deque[dict[str, Any]] = deque(maxlen=20)
        live_genai_adapter = (
            OpenAICompatibleAdapter.from_environment()
            if use_configured_genai
            else None
        )
        genai_adapter = (
            live_genai_adapter
            if live_genai_adapter is not None
            else GenAIAdapter()
        )
        self.active_provider = (
            "groq-live" if live_genai_adapter is not None else "simulated"
        )
        self.adapters = {
            "ml": _FailureInjectingAdapter(ClassicalMLAdapter()),
            "dl": _FailureInjectingAdapter(LocalDLAdapter()),
            "genai": _FailureInjectingAdapter(genai_adapter),
        }
        for tier, adapter in self.adapters.items():
            self.registry.register("model", tier, adapter)
        dl_adapter = self.adapters["dl"]
        if not isinstance(dl_adapter, EmbeddingAdapter):
            raise TypeError("The registered DL adapter must implement embed()")
        self.cache = TwoTierCache(max_size=256, semantic_capacity=256)
        self.cascading_engine = CascadingEngine(
            cache=self.cache,
            complexity_router=ComplexityRouter(),
            prefix_router=self.router,
            registry=self.registry,
            embedder=dl_adapter.embed,
            failure_threshold=1,
        )
        self.pareto_evaluator = ParetoEvaluator()
        self.shadow_runner = ShadowRunner(evaluator=self.pareto_evaluator)
        self.evolution_champion = ModelCandidate(
            name="GenAI Champion v1",
            tier="genai",
            cost_per_1k_tokens=0.02,
            avg_latency_ms=250.0,
            accuracy_score=1.0,
        )
        self.evolution_prompts = (
            BenchmarkPrompt("What is 6 multiplied by 7?", "42"),
            BenchmarkPrompt("What is the capital of France?", "Paris"),
            BenchmarkPrompt(
                "Return the exact text: orchestration-ready.",
                "orchestration-ready",
            ),
        )
        champion_outputs = {
            benchmark.prompt: benchmark.expected_output
            for benchmark in self.evolution_prompts
        }
        quantized_outputs = {
            self.evolution_prompts[0].prompt: "42",
            self.evolution_prompts[1].prompt: "Lyon",
            self.evolution_prompts[2].prompt: "orchestration-ready",
        }
        self.evolution_champion_adapter = _EvolutionBenchmarkAdapter(
            champion_outputs,
            work_factor=20_000,
        )
        self.evolution_candidates: dict[
            str, tuple[ModelCandidate, _EvolutionBenchmarkAdapter]
        ] = {
            "quantized-dl-v2": (
                ModelCandidate(
                    name="Quantized DL Candidate v2",
                    tier="dl",
                    cost_per_1k_tokens=0.004,
                    avg_latency_ms=35.0,
                    accuracy_score=0.85,
                ),
                _EvolutionBenchmarkAdapter(quantized_outputs, work_factor=20),
            ),
            "fast-genai-v2": (
                ModelCandidate(
                    name="Fast GenAI Candidate v2",
                    tier="genai",
                    cost_per_1k_tokens=0.009,
                    avg_latency_ms=145.0,
                    accuracy_score=1.0,
                ),
                _EvolutionBenchmarkAdapter(champion_outputs, work_factor=20),
            ),
        }
        for node_id in ("node-alpha", "node-beta", "node-gamma"):
            self.add_worker(node_id, weight=1)
        for prefix, tier in DEFAULT_PREFIXES.items():
            self.add_prefix(prefix, tier)

    def add_worker(self, node_id: str, weight: int) -> Worker:
        self.ring.add_node(node_id, weight=weight)
        worker = Worker(node_id=node_id, weight=weight)
        self.workers[node_id] = worker
        return worker

    def remove_worker(self, node_id: str) -> bool:
        if node_id not in self.workers:
            return False
        self.ring.remove_node(node_id)
        del self.workers[node_id]
        return True

    def add_prefix(self, prefix: str, tier: AdapterTier) -> None:
        self.router.register_route(prefix, tier)
        self.prefixes[prefix] = tier

    def remove_prefix(self, prefix: str) -> bool:
        deleted = self.router.delete_route(prefix)
        if deleted:
            del self.prefixes[prefix]
        return deleted

    def worker_snapshot(self) -> list[dict[str, Any]]:
        return [
            asdict(self.workers[node_id])
            for node_id in sorted(self.workers)
        ]

    def adapter_snapshot(self) -> list[dict[str, str]]:
        return [
            {
                "name": adapter.metadata.name,
                "version": adapter.metadata.version,
                "tier": adapter.tier,
            }
            for _, adapter in sorted(self.adapters.items())
        ]

    def prefix_snapshot(self) -> list[dict[str, str]]:
        return [
            {"prefix": prefix, "selected_tier": self.prefixes[prefix]}
            for prefix in sorted(self.prefixes)
        ]

    def ring_assignments(self) -> dict[str, str | None]:
        return {
            prefix: self.ring.get_node(prefix)
            for prefix in sorted(self.prefixes)
        }


def create_app(*, use_configured_genai: bool = True) -> FastAPI:
    """Create an isolated app/runtime, useful for local runs and API tests."""
    app = FastAPI(title="ChronosMesh Live Lab", version="0.2.0")
    runtime = Phase1Runtime(use_configured_genai=use_configured_genai)
    app.state.runtime = runtime
    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "active_phase": "Phase 3",
            "phase_status": "active",
            "active_provider": runtime.active_provider,
            "completed_phases": ["Phase 1", "Phase 2"],
            "status": "healthy",
            "registered_nodes": runtime.worker_snapshot(),
            "adapters": runtime.adapter_snapshot(),
        }

    @app.post("/api/route")
    def route(request: RouteRequest) -> dict[str, Any]:
        if request.system_prefix not in runtime.prefixes:
            default_tier: AdapterTier = (
                "ml" if request.preferred_tier == "auto" else request.preferred_tier
            )
            runtime.add_prefix(request.system_prefix, default_tier)
        tier = (
            runtime.prefixes[request.system_prefix]
            if request.preferred_tier == "auto"
            else request.preferred_tier
        )

        started = perf_counter_ns()
        try:
            decision: RoutingDecision = runtime.router.route(
                f"{request.system_prefix}\n{request.prompt}",
                selected_tier=tier,
            )
        except RoutingError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        latency_ms = round((perf_counter_ns() - started) / 1_000_000, 3)
        result = {
            **asdict(decision),
            "latency_ms": latency_ms,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        }
        runtime.last_routing_decisions.append(result)
        return result

    @app.post("/api/cascade", include_in_schema=False)
    @app.post("/api/infer")
    async def infer(request: InferRequest) -> dict[str, Any]:
        try:
            result = await runtime.cascading_engine.execute(
                request.prompt,
                system_prefix=request.system_prefix,
                preferred_tier=request.preferred_tier,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except CascadingError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        prediction = result.complexity_prediction
        selected_tier = result.selected_tier
        if prediction is None or selected_tier is None:
            raise RuntimeError("Successful cascading result is missing routing metadata")

        tier_path = (
            [f"Cache Hit ({result.cache_lookup.tier.title()})"]
            if result.cache_lookup.hit
            else [f"{tier.upper()} Tier" for tier in result.attempted_tiers]
        )
        payload = {
            "cache_tier": result.cache_lookup.tier,
            "selected_tier": selected_tier,
            "target_node": result.target_node,
            "complexity_score": prediction.complexity_score,
            "rationale": result.rationale,
            "response_text": str(result.output),
            "cost_usd": result.estimated_cost_usd,
            "savings_usd": result.savings_usd,
            "latency_ms": result.latency_ms,
            "tier_path": tier_path,
            "output": result.output,
            "cache": {
                "hit": result.cache_lookup.hit,
                "tier": result.cache_lookup.tier,
                "similarity": result.cache_lookup.similarity,
                "lookup_ms": result.cache_lookup.lookup_ms,
            },
            "complexity_prediction": asdict(prediction),
            "routing_decision": (
                asdict(result.routing_decision)
                if result.routing_decision is not None
                else None
            ),
            "estimated_cost_usd": result.estimated_cost_usd,
            "baseline_frontier_cost_usd": result.baseline_frontier_cost_usd,
            "estimated_model_latency_ms": result.estimated_model_latency_ms,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        }
        runtime.last_cascade_decisions.append(payload)
        return payload

    @app.post("/api/cache/clear")
    def clear_cache() -> dict[str, Any]:
        runtime.cache.clear()
        return {
            "cleared": True,
            "cache_size": len(runtime.cache.exact),
            "semantic_size": runtime.cache.semantic_size,
            "cache_stats": {
                "exact_hits": runtime.cache.exact_hits,
                "semantic_hits": runtime.cache.semantic_hits,
                "misses": runtime.cache.misses,
                "hit_ratio": runtime.cache.hit_ratio,
            },
        }

    @app.get("/api/phase2/state")
    def phase2_state() -> dict[str, Any]:
        return {
            "phase": "Phase 2: AI Tiers",
            "status": "active",
            "metrics": runtime.cascading_engine.metrics_snapshot(),
            "last_decisions": list(runtime.last_cascade_decisions),
        }

    @app.get("/api/metrics")
    def metrics_snapshot() -> dict[str, Any]:
        return runtime.cascading_engine.metrics.snapshot()

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(
            runtime.cascading_engine.metrics.to_prometheus(),
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    @app.get("/api/observability")
    def observability() -> dict[str, Any]:
        metrics = runtime.cascading_engine.metrics.snapshot()
        error_count = sum(metrics["error_counts"].values())
        successful_adapter_calls = sum(
            runtime.cascading_engine.tier_distribution.values()
        )
        attempts = successful_adapter_calls + error_count
        error_rate = error_count / attempts if attempts else 0.0
        adapters: dict[str, dict[str, Any]] = {}
        for tier, adapter in runtime.adapters.items():
            breaker = runtime.cascading_engine.circuit_breaker_for(
                adapter.metadata.name
            ).snapshot()
            adapters[tier] = {
                "adapter_id": adapter.metadata.name,
                "state": str(breaker["state"]).upper(),
                "failure_count": breaker["failure_count"],
                "cooldown_remaining_s": float(breaker["retry_after_s"] or 0.0),
                "failure_simulated": adapter.failure_simulated,
            }
        return {
            "p50_ms": metrics["p50_ms"],
            "p95_ms": metrics["p95_ms"],
            "p99_ms": metrics["p99_ms"],
            "ttft_p95_ms": metrics["ttft_p95_ms"],
            "ttft_p99_ms": metrics["ttft_p99_ms"],
            "error_rate": error_rate,
            "error_rate_pct": error_rate * 100.0,
            "error_count": error_count,
            "request_count": runtime.cascading_engine.successful_requests,
            "adapter_attempt_count": attempts,
            "adapters": adapters,
        }

    @app.post("/api/chaos/toggle-failure")
    def toggle_adapter_failure(request: ChaosToggleRequest) -> dict[str, Any]:
        adapter = runtime.adapters[request.adapter_tier]
        adapter.failure_simulated = request.fail
        return {
            "adapter_tier": request.adapter_tier,
            "adapter_id": adapter.metadata.name,
            "failure_simulated": adapter.failure_simulated,
        }

    @app.get("/api/evolution/candidates")
    def evolution_candidates() -> dict[str, Any]:
        return {
            "champion": asdict(runtime.evolution_champion),
            "candidates": [
                {
                    "candidate_id": candidate_id,
                    **asdict(candidate),
                }
                for candidate_id, (candidate, _) in sorted(
                    runtime.evolution_candidates.items()
                )
            ],
        }

    @app.post("/api/evolution/benchmark")
    async def evolution_benchmark(
        request: EvolutionBenchmarkRequest,
    ) -> dict[str, Any]:
        selected = runtime.evolution_candidates.get(request.candidate_id)
        if selected is None:
            raise HTTPException(status_code=404, detail="Evolution candidate not found")
        candidate, candidate_adapter = selected
        result = await runtime.shadow_runner.run(
            champion=runtime.evolution_champion,
            champion_adapter=runtime.evolution_champion_adapter,
            candidate=candidate,
            candidate_adapter=candidate_adapter,
            benchmark_prompts=runtime.evolution_prompts,
        )
        return {
            "champion": asdict(result.champion),
            "candidate": asdict(result.candidate),
            "deltas": {
                "cost_pct": result.cost_delta_pct,
                "latency_pct": result.latency_delta_pct,
                "accuracy_pct": result.accuracy_delta_pct,
            },
            "verdict": result.verdict.value,
            "rationale": result.rationale,
            "markdown_row": BenchmarksLedger.format_row(result),
        }

    @app.post("/api/nodes/add")
    def add_node(request: NodeAddRequest) -> dict[str, Any]:
        try:
            worker = runtime.add_worker(request.node_id, weight=request.weight)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "added": True,
            "node": asdict(worker),
            "nodes": runtime.worker_snapshot(),
            "ring_assignments": runtime.ring_assignments(),
        }

    @app.delete("/api/nodes/{node_id}")
    def remove_node(node_id: str) -> dict[str, Any]:
        if not runtime.remove_worker(node_id):
            raise HTTPException(status_code=404, detail="Worker node not found")
        return {
            "removed": True,
            "node_id": node_id,
            "nodes": runtime.worker_snapshot(),
            "ring_assignments": runtime.ring_assignments(),
        }

    @app.post("/api/prefixes/add")
    def add_prefix(request: PrefixAddRequest) -> dict[str, Any]:
        runtime.add_prefix(request.prefix, request.selected_tier)
        return {
            "added": True,
            "prefix": request.prefix,
            "selected_tier": request.selected_tier,
            "complexity": "O(L)",
            "trie_prefixes": runtime.prefix_snapshot(),
        }

    @app.delete("/api/prefixes")
    def remove_prefix(request: PrefixDeleteRequest) -> dict[str, Any]:
        if not runtime.remove_prefix(request.prefix):
            raise HTTPException(status_code=404, detail="Prefix not found")
        return {
            "deleted": True,
            "prefix": request.prefix,
            "complexity": "O(L)",
            "trie_prefixes": runtime.prefix_snapshot(),
        }

    @app.get("/api/state")
    def state() -> dict[str, Any]:
        cache_stats = {
            "exact_hits": runtime.cache.exact_hits,
            "semantic_hits": runtime.cache.semantic_hits,
            "misses": runtime.cache.misses,
            "hit_ratio": runtime.cache.hit_ratio,
        }
        cascade_metrics = runtime.cascading_engine.metrics_snapshot()
        return {
            "active_phase": "Phase 1",
            "trie_prefixes": runtime.prefix_snapshot(),
            "hash_ring_nodes": runtime.worker_snapshot(),
            "ring_assignments": runtime.ring_assignments(),
            "registered_adapters": runtime.adapter_snapshot(),
            "last_routing_decisions": list(runtime.last_routing_decisions),
            "cache_stats": cache_stats,
            "tier_distribution": cascade_metrics["tier_distribution"],
            "total_requests": cascade_metrics["successful_requests"],
            "total_cost_usd": runtime.cascading_engine.total_estimated_cost_usd,
            "total_savings_usd": runtime.cascading_engine.total_savings_usd,
            "observability_metrics": runtime.cascading_engine.metrics.snapshot(),
        }

    return app


app = create_app()
