"""Backward-compatible import for the manual LRU implementation.

get/put/delete are O(1) average using the linked-list and hash-map structure
implemented in two_tier_cache.py.
Product metric: Cost Reduction through fewer repeated inference calls.

ASCII:
  [lru import] -> [manual LRU] -> [O(1) exact lookup]
"""

from core.dsa.two_tier_cache import LRUCache

__all__ = ["LRUCache"]
