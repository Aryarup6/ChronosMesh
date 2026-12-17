# ChronosMesh

ChronosMesh is a modular distributed AI orchestration engine designed around replaceable adapters and explicit data structures.

## Phase 1 vertical slice

The first implementation contains:

- A typed plugin registry
- An asynchronous DAG executor with cycle detection and critical-path estimation
- An exact LRU cache
- A two-tier cache contract and cosine-similarity semantic cache
- A priority min-heap
- A consistent-hash ring
- A radix trie

Each implementation documents its problem, algorithm, complexity, trade-offs, and ASCII data-flow view.

## Run

```powershell
python -m pip install -e ".[test]"
python -m pytest -q
python tests/benchmarks/dsa_benchmarks.py
```
