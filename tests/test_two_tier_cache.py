import pytest

from core.dsa.two_tier_cache import LRUCache, TwoTierCache


def test_lru_evicts_the_least_recently_used_key() -> None:
    cache: LRUCache[str, int] = LRUCache(max_size=2)
    cache.put("first", 1)
    cache.put("second", 2)

    assert cache.get("first") == 1
    cache.put("third", 3)

    assert cache.get("second") is None
    assert cache.get("first") == 1
    assert cache.get("third") == 3


def test_exact_lookup_uses_normalized_prompt() -> None:
    cache = TwoTierCache(max_size=4)
    cache.put("  Summarize   this report.  ", "cached result")

    result = cache.lookup("summarize this report.")

    assert result.hit
    assert result.tier == "exact"
    assert result.value == "cached result"
    assert result.similarity == 1.0
    assert result.lookup_ms >= 0


def test_semantic_lookup_returns_near_duplicate_match() -> None:
    cache = TwoTierCache(max_size=4, similarity_threshold=0.90)
    cache.put("Explain consistent hashing", "cached explanation", [1.0, 0.0])

    result = cache.lookup("Describe hash rings", [0.99, 0.01])

    assert result.hit
    assert result.tier == "semantic"
    assert result.value == "cached explanation"
    assert result.similarity >= 0.90


def test_semantic_lookup_misses_below_threshold() -> None:
    cache = TwoTierCache(max_size=4, similarity_threshold=0.90)
    cache.put("Explain consistent hashing", "cached explanation", [1.0, 0.0])

    result = cache.lookup("Explain vector databases", [0.0, 1.0])

    assert not result.hit
    assert result.tier == "miss"
    assert result.value is None
    assert result.similarity == 0.0


def test_hit_ratio_tracks_exact_semantic_and_missed_lookups() -> None:
    cache = TwoTierCache(max_size=4, similarity_threshold=0.90)
    cache.put("the exact prompt", "exact value", [1.0, 0.0])
    cache.put("another prompt", "semantic value", [0.0, 1.0])

    cache.lookup("the exact prompt", [1.0, 0.0])
    cache.lookup("nearby prompt", [0.01, 0.99])
    cache.lookup("unrelated prompt", [-1.0, 0.0])

    assert cache.exact_hits == 1
    assert cache.semantic_hits == 1
    assert cache.misses == 1
    assert cache.hit_ratio == pytest.approx(2 / 3)


def test_semantic_buffer_is_bounded() -> None:
    cache = TwoTierCache(max_size=4, semantic_capacity=1)
    cache.put("first prompt", "first", [1.0, 0.0])
    cache.put("second prompt", "second", [0.0, 1.0])

    result = cache.lookup("first variant", [1.0, 0.0])

    assert not result.hit
    assert result.tier == "miss"
    assert cache.semantic_size == 1
