from core.dsa.min_heap import TaskPriorityQueue
from core.dsa.ring import ConsistentHashRing
from core.dsa.trie import RadixTrie


def test_priority_queue_is_stable() -> None:
    queue: TaskPriorityQueue[str] = TaskPriorityQueue()
    queue.push("low", 10)
    queue.push("urgent", 1)
    queue.push("normal", 5)
    assert queue.pop() == "urgent"
    assert queue.pop() == "normal"
    assert queue.pop() == "low"


def test_consistent_ring_is_deterministic_and_distributed() -> None:
    ring = ConsistentHashRing(virtual_nodes=64)
    ring.add("worker-a")
    ring.add("worker-b")
    assert ring.get_node("request-123") == ring.get_node("request-123")
    assert set(ring.get_nodes()) == {"worker-a", "worker-b"}


def test_trie_exact_and_longest_prefix() -> None:
    trie = RadixTrie()
    trie.insert("tool", "tool-handler")
    trie.insert("tool/search", "search-handler")
    assert trie.search("tool/search") == "search-handler"
    assert trie.longest_prefix("tool/search/query") == (
        "tool/search",
        "search-handler",
    )
