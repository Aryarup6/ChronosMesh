"""Radix-style prefix trie for prompt/tool-route lookup.

Problem:
  Match KV-cache prefixes or tool routes before scanning many route strings.
Data structure:
  Character trie with terminal values.
Complexity:
  insert/search/delete O(L), longest prefix O(L), space O(total chars).
Trade-off:
  Character nodes are educationally transparent but memory-heavy; a compressed
  radix tree can replace this implementation behind the same interface.

ASCII:
  "" -> t -> h -> e -> $tool
"""

from __future__ import annotations

from typing import Any


class _TrieNode:
    __slots__ = ("children", "value", "terminal")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.value: Any = None
        self.terminal = False


class RadixTrie:
    """Prefix trie for exact and longest-prefix matching."""

    def __init__(self) -> None:
        self._root = _TrieNode()

    def insert(self, text: str, value: Any) -> None:
        """Insert text and value; O(L)."""
        node = self._root
        for character in text:
            node = node.children.setdefault(character, _TrieNode())
        node.value = value
        node.terminal = True

    def search(self, text: str) -> Any | None:
        """Search exact text; O(L)."""
        node = self._root
        for character in text:
            node = node.children.get(character)  # type: ignore[assignment]
            if node is None:
                return None
        return node.value if node.terminal else None

    def longest_prefix(self, text: str) -> tuple[str, Any] | None:
        """Find longest registered prefix; O(L)."""
        node = self._root
        longest_length = 0
        longest_value: Any = None
        found = False
        for length, character in enumerate(text, start=1):
            node = node.children.get(character)
            if node is None:
                break
            if node.terminal:
                longest_length = length
                longest_value = node.value
                found = True
        if not found:
            return None
        return text[:longest_length], longest_value

    def delete(self, text: str) -> bool:
        """Delete an exact key and prune unused nodes; O(L)."""
        node = self._root
        path: list[tuple[_TrieNode, str, _TrieNode]] = []
        for character in text:
            child = node.children.get(character)
            if child is None:
                return False
            path.append((node, character, child))
            node = child

        if not node.terminal:
            return False

        node.terminal = False
        node.value = None
        for parent, character, child in reversed(path):
            if child.terminal or child.children:
                break
            del parent.children[character]
        return True
