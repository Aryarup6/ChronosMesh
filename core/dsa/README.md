# Core DSA

## Why these structures

- **DAG:** Kahn topological sorting gives deterministic dependency validation and
  exposes parallel branches with one graph traversal.
- **LRU:** A hash map plus doubly linked list gives O(1) exact hits.
- **Priority heap:** Binary heap gives fast SLA scheduling without sorting every request.
- **Consistent ring:** Virtual nodes minimize remapping when workers join or leave.
- **Trie:** Prefix traversal enables exact lookup, longest-prefix matching, and
  deletion of tool/route keys.
- **Semantic cache:** A vector-store protocol allows HNSW/ANN replacement behind stable calls.

## Complexity reference

| Module | Insert/Put | Lookup/Get | Memory |
|---|---:|---:|---:|
| DAG validation | O(1)/E | O(V+E) | O(V+E) |
| LRU | O(1) | O(1) | O(C) |
| Heap | O(log n) | O(1) peek | O(n) |
| Hash ring lookup | O(v log n) | O(log n) | O(n*v) |
| Trie | O(L) | O(L) | O(total characters) |
| Brute-force vectors | O(d) | O(n*d) | O(n*d) |
