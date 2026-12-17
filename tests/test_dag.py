import asyncio

import pytest

from core.dsa.dag import DAGExecutionError, DAGNode, DirectedAcyclicGraph


@pytest.mark.asyncio
async def test_dag_executes_dependencies_and_parallel_branches() -> None:
    dag: DirectedAcyclicGraph[int] = DirectedAcyclicGraph()

    async def root(_: dict[object, int]) -> int:
        await asyncio.sleep(0)
        return 2

    async def left(inputs: dict[object, int]) -> int:
        await asyncio.sleep(0)
        return inputs["root"] * 3

    async def right(inputs: dict[object, int]) -> int:
        await asyncio.sleep(0.01)
        return inputs["root"] + 4

    async def joined(inputs: dict[object, int]) -> int:
        return inputs["left"] + inputs["right"]

    dag.add_node(DAGNode("root", root, 10))
    dag.add_node(DAGNode("left", left, 20))
    dag.add_node(DAGNode("right", right, 30))
    dag.add_node(DAGNode("joined", joined, 5))
    dag.add_edge("root", "left")
    dag.add_edge("root", "right")
    dag.add_edge("left", "joined")
    dag.add_edge("right", "joined")

    result = await dag.execute()

    assert result["joined"] == 12
    assert dag.critical_path_latency_ms() == 45


def test_dag_rejects_cycle() -> None:
    dag: DirectedAcyclicGraph[int] = DirectedAcyclicGraph()

    async def identity(_: dict[object, int]) -> int:
        return 1

    dag.add_node(DAGNode("a", identity))
    dag.add_node(DAGNode("b", identity))
    dag.add_edge("a", "b")
    dag.add_edge("b", "a")

    with pytest.raises(DAGExecutionError, match="Cycle"):
        dag.topological_order()
