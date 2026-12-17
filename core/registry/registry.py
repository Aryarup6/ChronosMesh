"""Runtime plugin discovery and lookup.

Problem:
  Core logic must not import concrete models, vector stores, or providers.
Data structure:
  Hash map keyed by plugin kind and name.
Complexity:
  register/get/unregister O(1) average; list O(n); space O(n).
Future-proof:
  Plugins can be registered dynamically from entry points or configuration.
"""

from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Any, Generic, TypeVar

T = TypeVar("T")


@dataclass(slots=True)
class _RegistryEntry(Generic[T]):
    plugin: T


class PluginRegistry:
    """Thread-safe, in-memory dynamic plugin registry."""

    def __init__(self) -> None:
        self._plugins: dict[tuple[str, str], _RegistryEntry[Any]] = {}
        self._lock = RLock()

    def register(self, kind: str, name: str, plugin: T) -> None:
        """Register or replace a plugin; O(1) average."""
        if not kind or not name:
            raise ValueError("kind and name are required")
        with self._lock:
            self._plugins[(kind, name)] = _RegistryEntry(plugin)

    def get(self, kind: str, name: str) -> Any | None:
        """Look up a plugin; O(1) average."""
        with self._lock:
            entry = self._plugins.get((kind, name))
            return entry.plugin if entry else None

    def unregister(self, kind: str, name: str) -> bool:
        """Remove a plugin; O(1) average."""
        with self._lock:
            return self._plugins.pop((kind, name), None) is not None

    def list_plugins(self, kind: str | None = None) -> list[Any]:
        """List plugins optionally filtered by kind; O(n)."""
        with self._lock:
            return [
                entry.plugin
                for (plugin_kind, _), entry in self._plugins.items()
                if kind is None or plugin_kind == kind
            ]
