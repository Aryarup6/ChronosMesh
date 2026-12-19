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

## Built & Verified So Far

| Status | Component | Big-O complexity | Real-world product impact |
|---|---|---|---|
| [x] | `RadixTrie` | Insert, search, longest-prefix match, delete: O(L); space: O(total prefix characters) | Matches prompt and tool routes without scanning every configured route. |
| [x] | `ConsistentHashRing` | `get_node`: O(log M); `get_nodes`: O(log M + M) worst case; add/remove: O(K(M + K)) | Limits key remapping as workers scale, helping preserve warm KV caches; ordered candidates support fallback. |
| [x] | `PluginRegistry` | Register/get/unregister: O(1) average; list: O(N) | Keeps model adapters replaceable, reducing provider coupling and integration effort. |
| [x] | `PrefixRouter` | Route: O(P + log M + M + N) worst case | Keeps matching prefixes on the same worker when possible and falls back when an adapter is unavailable, supporting cost efficiency and reliability. |

Here, `L` is prefix length, `P` is prompt length, `N` is the number of registered
workers, `M` is the total number of virtual ring tokens, and `K` is the number
of tokens belonging to one node. `cache_locality_hit` reports repeated
prefix-to-worker affinity; it is not direct KV-cache telemetry.

## Phase 1 vertical slice

The current implementation also includes an asynchronous DAG executor, an
exact LRU cache, a two-tier semantic-cache contract, a priority min-heap, and
unit tests and benchmarks for the core data structures.

## Run

```powershell
python -m pip install -e ".[test]"
python -m pip install -r server/requirements.txt
python -m pytest -q
python tests/benchmarks/dsa_benchmarks.py
```

Start the live Phase 1 inspection API and open its interactive docs:

```powershell
uvicorn server.app:app --reload
```

Open `http://127.0.0.1:8000/` for the live dashboard or
`http://127.0.0.1:8000/docs` to inspect and exercise the API.
