"""Strict interfaces for replaceable ChronosMesh components."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class PluginMetadata:
    name: str
    version: str
    kind: str


@dataclass(frozen=True, slots=True)
class TaskResponse:
    """Normalized text result returned by provider-backed task adapters."""

    output: str
    model: str
    provider: str


@runtime_checkable
class ModelAdapter(Protocol):
    """Contract for ML, DL, embedding, and GenAI implementations."""

    metadata: PluginMetadata

    async def predict(self, payload: Any) -> Any:
        """Produce a model result or raise a provider-specific adapter error."""
        ...


@runtime_checkable
class CacheProtocol(Protocol):
    """Contract for exact or semantic cache implementations."""

    async def get(self, key: str) -> Any | None:
        ...

    async def put(self, key: str, value: Any) -> None:
        ...


@runtime_checkable
class VectorStoreProtocol(Protocol):
    """Contract for HNSW or other approximate vector indexes."""

    async def add(self, key: str, vector: list[float], payload: Any) -> None:
        ...

    async def search(
        self, vector: list[float], limit: int = 1
    ) -> list[tuple[str, float, Any]]:
        ...
