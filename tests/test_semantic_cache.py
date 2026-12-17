import pytest

from core.dsa.semantic_cache import BruteForceVectorStore, TwoTierCache


@pytest.mark.asyncio
async def test_semantic_cache_finds_above_threshold() -> None:
    vector_store = BruteForceVectorStore()
    cache = TwoTierCache(10, vector_store, similarity_threshold=0.90)
    await cache.put_semantic("summary-a", [1.0, 0.0], "cached answer")
    match = await cache.get_semantic([0.99, 0.01])
    assert match is not None
    assert match[0] == "summary-a"
    assert match[2] == "cached answer"


@pytest.mark.asyncio
async def test_semantic_cache_rejects_below_threshold() -> None:
    vector_store = BruteForceVectorStore()
    cache = TwoTierCache(10, vector_store, similarity_threshold=0.90)
    await cache.put_semantic("english-a", [1.0, 0.0], "cached answer")
    match = await cache.get_semantic([0.0, 1.0])
    assert match is None
