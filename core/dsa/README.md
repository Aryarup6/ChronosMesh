# Core DSA

## Why these structures

- **DAG:** Kahn topological sorting gives deterministic dependency validation and
  exposes parallel branches with one graph traversal.
- **LRU:** A hash map plus doubly linked list gives O(1) exact hits.
- **Two-tier cache:** Normalized exact prompts use O(1) LRU lookup; a bounded
  cosine scan finds semantic matches in O(N*D), avoiding redundant inference.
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
| Two-tier cache | O(1) exact / O(D) semantic put | O(1) exact / O(N*D) semantic | O(C + N*D) |
| Heap | O(log n) | O(1) peek | O(n) |
| Hash ring | O(K*(M+K)) add/remove | O(log M) node lookup | O(M) |
| Trie | O(L) | O(L) | O(total characters) |
| Brute-force vectors | O(d) | O(n*d) | O(n*d) |

For the weighted hash ring, `M` is the total number of virtual tokens across
all nodes and `K` is the number of tokens belonging to the node being added or
removed. Node lookup preserves warm cache placement as workers scale; ordered
fallback lookup trades up to O(M) scanning for replica diversity.
