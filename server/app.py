"""Lightweight live API for inspecting ChronosMesh Phase 1.

Problem:
  Make the core routing and data structures observable through a small local
  server while later phases are being built.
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

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter_ns
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from core.dsa.consistent_hash_ring import ConsistentHashRing
from core.dsa.trie import RadixTrie
from core.registry.protocols import PluginMetadata
from core.registry.registry import PluginRegistry
from core.router.prefix_router import PrefixRouter, RoutingError, RoutingDecision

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


@dataclass(frozen=True, slots=True)
class Worker:
    node_id: str
    weight: int


@dataclass(slots=True)
class MockModelAdapter:
    """Local adapter placeholder with the same contract as production plugins."""

    metadata: PluginMetadata
    tier: AdapterTier

    async def predict(self, payload: Any) -> dict[str, Any]:
        return {"tier": self.tier, "payload": payload}


class Phase1Runtime:
    """Own the in-memory Phase 1 structures used by the API."""

    def __init__(self) -> None:
        self.trie = RadixTrie()
        self.ring = ConsistentHashRing()
        self.registry = PluginRegistry()
        self.router = PrefixRouter(self.ring, self.registry, trie=self.trie)
        self.workers: dict[str, Worker] = {}
        self.adapters: dict[str, MockModelAdapter] = {}
        self.prefixes: dict[str, AdapterTier] = {}
        self.last_routing_decisions: deque[dict[str, Any]] = deque(maxlen=20)

        for tier in ("ml", "dl", "genai"):
            adapter = MockModelAdapter(
                metadata=PluginMetadata(name=f"mock-{tier}", version="mock", kind=tier),
                tier=tier,
            )
            self.registry.register("model", tier, adapter)
            self.adapters[tier] = adapter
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


def create_app() -> FastAPI:
    """Create an isolated app/runtime, useful for local runs and API tests."""
    app = FastAPI(title="ChronosMesh Phase 1 Test Server", version="0.1.0")
    runtime = Phase1Runtime()
    app.state.runtime = runtime
    static_dir = Path(__file__).parent / "static"
    app.mount("/static", StaticFiles(directory=static_dir), name="static")

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(static_dir / "index.html")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "active_phase": "Phase 1",
            "phase_status": "complete",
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
        return {
            "active_phase": "Phase 1",
            "trie_prefixes": runtime.prefix_snapshot(),
            "hash_ring_nodes": runtime.worker_snapshot(),
            "ring_assignments": runtime.ring_assignments(),
            "registered_adapters": runtime.adapter_snapshot(),
            "last_routing_decisions": list(runtime.last_routing_decisions),
        }

    return app


app = create_app()
