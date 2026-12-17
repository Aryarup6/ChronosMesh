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


def test_trie_delete_preserves_prefixes_and_siblings() -> None:
    trie = RadixTrie()
    trie.insert("tool", "tool-handler")
    trie.insert("tool/search", "search-handler")
    trie.insert("tool/suggest", "suggest-handler")

    assert trie.delete("tool/search")
    assert trie.search("tool/search") is None
    assert trie.search("tool") == "tool-handler"
    assert trie.search("tool/suggest") == "suggest-handler"
    assert not trie.delete("tool/search")


def test_trie_delete_prunes_only_unneeded_nodes() -> None:
    trie = RadixTrie()
    trie.insert("tool/search", "search-handler")
    trie.insert("tool/suggest", "suggest-handler")

    assert trie.delete("tool/search")
    assert trie.search("tool/search") is None
    assert trie.search("tool/suggest") == "suggest-handler"
    assert trie.delete("tool/suggest")
    assert trie.search("tool/suggest") is None
    assert not trie.delete("tool/suggest")


def test_trie_delete_handles_empty_key_and_none_value() -> None:
    trie = RadixTrie()
    trie.insert("", None)

    assert trie.delete("")
    assert not trie.delete("")
