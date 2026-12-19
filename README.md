# ChronosMesh

ChronosMesh is an open-source, plugin-based distributed AI orchestration
engine built around replaceable adapters and explicit data structures.

## The problem: AI Inference Tax & Model Entropy

Production inference carries a tax in compute and token costs, latency, and
operational effort. Repeated work and inefficient routing raise that cost.
Meanwhile, a fast-changing model and provider ecosystem creates integration
duplication, brittle routing, and expensive migrations.

## Vision: Autopilot for AI Inference

ChronosMesh is the vendor-neutral orchestration layer that helps teams choose
and execute the right inference path for each request.

## Request architecture

```text
[Request]
   |
[RadixTrie: longest-prefix match]
   | matched prefix
[ConsistentHashRing: worker / fallback]
   | target node
[PluginRegistry: resolve adapter]
   | ModelAdapter
[Inference]
```

## Phase 2 cascading architecture

```text
                  +--> [Exact LRU] --------hit--------+
[Prompt + prefix] |                                  |
                  +--> [Semantic cosine scan] --hit--+--> [Cached response]
                               | miss
                               v
                     [ComplexityRouter]
                               |
        [PrefixRouter: RadixTrie -> ConsistentHashRing]
                               |
                      [PluginRegistry]
                               |
              [ML Tier -> DL Tier -> GenAI fallback]
                               |
                 [Response + cost/savings metrics]
```

The complexity score selects the initial tier on a cache miss. An explicit
preferred tier can override that initial choice; adapter failures fall through
to the next available tier.

## Built & Verified So Far

| Status | Component | Big-O complexity | Real-world product impact |
|---|---|---|---|
| [x] | `RadixTrie` | Insert, search, longest-prefix match, delete: O(L); space: O(total prefix characters) | Matches prompt and tool routes without scanning every configured route. |
| [x] | `ConsistentHashRing` | `get_node`: O(log M); `get_nodes`: O(log M + M) worst case; add/remove: O(K(M + K)) | Limits key remapping as workers scale, helping preserve warm KV caches; ordered candidates support fallback. |
| [x] | `PluginRegistry` | Register/get/unregister: O(1) average; list: O(N) | Keeps model adapters replaceable, reducing provider coupling and integration effort. |
| [x] | `PrefixRouter` | Route: O(P + log M + M + N) worst case | Keeps matching prefixes on the same worker when possible and falls back when an adapter is unavailable, supporting cost efficiency and reliability. |
| [x] | `LRUCache` | Get/put: O(1) average; space: O(C) | Serves repeated normalized prompts quickly and evicts old entries to bound memory. |
| [x] | `TwoTierCache` | Exact: O(1) after O(P) normalization; semantic: O(N*D) bounded scan | Reuses exact and near-duplicate inference results to reduce cost and TTFT. |
| [x] | `ComplexityRouter` | O(P + S) | Scores prompt and system-prefix complexity to use the least-cost capable tier. |
| [x] | `ModelAdapters` | Registry dispatch: O(1); local embedding: O(T + D) | Keeps ML, DL, and GenAI implementations replaceable; includes deterministic local embeddings and an optional GenAI backend callback. |
| [x] | `CascadingEngine` | O(P + N*D + T*N) worst case | Tries cache before inference, falls back across adapters, and accumulates GenAI-frontier cost savings. |

Here, `L` is prefix length, `P` is prompt length, `N` is the number of registered
workers, `M` is the total number of virtual ring tokens, `K` is the number
of tokens belonging to one node, `S` is system-prefix length, `D` is embedding
dimension, and `T` is the number of model tiers. `cache_locality_hit` reports
repeated prefix-to-worker affinity; it is not direct KV-cache telemetry.

## Phase 1 and 2 vertical slices

Phase 1 includes an asynchronous DAG executor, exact LRU and bounded semantic
cache, priority min-heap, and unit tests and benchmarks for the core data
structures.

Phase 2 adds an explainable complexity scorer, replaceable ML/DL/GenAI
adapters, a hash-based TF-IDF-style local embedder, and a cache-first cascading
engine. The live dashboard exercises `POST /api/infer` and displays cache
hit/miss counters and cumulative estimated savings against the GenAI frontier
baseline. Phase 2 inference is available at `POST /api/infer`, cache clearing
at `POST /api/cache/clear`, and aggregate cache/tier/cost metrics in
`GET /api/state`. Costs are deterministic estimates, not provider billing
telemetry.

## Run

```powershell
python -m pip install -e ".[test]"
python -m pip install -r server/requirements.txt
python -m pytest -q
python tests/benchmarks/dsa_benchmarks.py
```

Start the live Phase 1/2 inspection API and open its interactive docs:

```powershell
uvicorn server.app:app --reload
```

Open `http://127.0.0.1:8000/` for the live dashboard or
`http://127.0.0.1:8000/docs` to inspect and exercise the API.
