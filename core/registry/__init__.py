"""Dynamic plugin contracts and registry."""

from core.registry.protocols import CacheProtocol, ModelAdapter, PluginMetadata, VectorStoreProtocol
from core.registry.registry import PluginRegistry

__all__ = [
    "CacheProtocol",
    "ModelAdapter",
    "PluginMetadata",
    "PluginRegistry",
    "VectorStoreProtocol",
]
