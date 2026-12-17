"""DAG execution engine.

Problem:
  AI pipelines contain dependencies, fan-out branches, and latency-sensitive paths.
Data structure:
  Adjacency-list graph plus indegrees and Kahn's topological-sort queue.
Complexity:
  Add node/edge O(1) amortized; validation/topological sort O(V + E);
  critical-path computation O(V + E); execute O(V + E) plus node work.
Why:
  Dependencies are explicit, cycles are rejected before execution, and parallel
  ready nodes can run together.
Trade-off:
  The executor is in-memory; durable distributed execution belongs behind a
  future WorkflowBackend adapter.

ASCII:
  [embed] -> [retrieve] -> [generate]
      \\--------> [validate] --------/
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Generic, Hashable, TypeVar

T = TypeVar("T")
NodeId = Hashable
NodeFunction = Callable[[dict[NodeId, T]], Awaitable[T]]


class DAGExecutionError(RuntimeError):
    """Raised when a DAG is invalid or node execution fails."""


@dataclass(frozen=True, slots=True)
class DAGNode(Generic[T]):
    """A DAG node and its estimated execution latency."""

    node_id: NodeId
    function: NodeFunction
    estimated_latency_ms: float = 0.0


class DirectedAcyclicGraph(Generic[T]):
    """Async DAG executor with cycle detection and critical-path estimation."""

    def __init__(self) -> None:
        self._nodes: dict[NodeId, DAGNode[T]] = {}
        self._dependencies: dict[NodeId, set[NodeId]] = {}
        self._dependents: dict[NodeId, set[NodeId]] = {}

    def add_node(self, node: DAGNode[T]) -> None:
        """Add a node. O(1) amortized."""
        if node.node_id in self._nodes:
            raise ValueError(f"Duplicate node: {node.node_id!r}")
        if node.estimated_latency_ms < 0:
            raise ValueError("Estimated latency must be non-negative")
        self._nodes[node.node_id] = node
        self._dependencies[node.node_id] = set()
        self._dependents[node.node_id] = set()

    def add_edge(self, source: NodeId, target: NodeId) -> None:
        """Add source -> target. O(1) amortized."""
        if source not in self._nodes or target not in self._nodes:
            raise ValueError("Both edge endpoints must be registered")
        self._dependencies[target].add(source)
        self._dependents[source].add(target)

    def topological_order(self) -> list[NodeId]:
        """Return a deterministic-ready Kahn topological order; O(V + E)."""
        indegree = {node_id: len(deps) for node_id, deps in self._dependencies.items()}
        ready = sorted(
            (node_id for node_id, degree in indegree.items() if degree == 0),
            key=str,
        )
        order: list[NodeId] = []
        index = 0
        while index < len(ready):
            node_id = ready[index]
            index += 1
            order.append(node_id)
            for dependent in sorted(self._dependents[node_id], key=str):
                indegree[dependent] -= 1
                if indegree[dependent] == 0:
                    ready.append(dependent)
        if len(order) != len(self._nodes):
            raise DAGExecutionError("Cycle detected in DAG")
        return order

    def critical_path_latency_ms(self) -> float:
        """Longest dependency path in estimated latency; O(V + E)."""
        earliest: dict[NodeId, float] = {}
        for node_id in self.topological_order():
            dependency_finish = max(
                (earliest[dependency] for dependency in self._dependencies[node_id]),
                default=0.0,
            )
            earliest[node_id] = (
                dependency_finish + self._nodes[node_id].estimated_latency_ms
            )
        return max(earliest.values(), default=0.0)

    async def execute(self, initial_values: dict[str, T] | None = None) -> dict[NodeId, T]:
        """Execute independent nodes concurrently; O(V + E) graph work."""
        order = self.topological_order()
        remaining_dependencies = {
            node_id: set(deps) for node_id, deps in self._dependencies.items()
        }
        outputs: dict[NodeId, T] = dict(initial_values or {})  # type: ignore[assignment]
        running: dict[asyncio.Task[T], NodeId] = {}

        while len(outputs) < len(self._nodes) or running:
            ready = [
                node_id
                for node_id in order
                if node_id not in outputs
                and not remaining_dependencies[node_id] - outputs.keys()
            ]
            if not ready and not running:
                raise DAGExecutionError("DAG stalled: unresolved dependencies")

            for node_id in ready:
                node = self._nodes[node_id]
                task = asyncio.create_task(
                    node.function(dict(outputs))
                )
                running[task] = node_id

            if running:
                done, pending = await asyncio.wait(
                    set(running), return_when=asyncio.FIRST_COMPLETED
                )
                for task in done:
                    node_id = running.pop(task)
                    try:
                        result = await task
                    except Exception as exc:
                        raise DAGExecutionError(f"Node execution failed: {exc}") from exc
                    outputs[node_id] = result
                running = {task: node for task, node in running.items() if task in pending}

        return outputs
