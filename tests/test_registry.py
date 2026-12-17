from dataclasses import dataclass

from core.registry.protocols import PluginMetadata
from core.registry.registry import PluginRegistry


@dataclass
class DummyModel:
    metadata: PluginMetadata

    async def predict(self, payload: object) -> object:
        return payload


def test_registry_register_get_replace_and_unregister() -> None:
    registry = PluginRegistry()
    model = DummyModel(PluginMetadata("echo", "1", "model"))
    registry.register("model", "echo", model)
    assert registry.get("model", "echo") is model
    assert registry.get("model", "missing") is None
    assert registry.unregister("model", "echo")
    assert not registry.unregister("model", "echo")
