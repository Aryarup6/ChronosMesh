# ChronosMesh

[![Live Demo](https://img.shields.io/badge/Live_Demo-chronosmesh.onrender.com-2ea44f?style=for-the-badge)](https://chronosmesh.onrender.com)

> Note: Hosted on Render's free tier—initial load may take ~50s if waking from sleep.

![ChronosMesh Architecture Flowchart](docs/assets/chronosmesh-architecture.svg)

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
| [x] | `CircuitBreaker` | State checks/transitions: O(1) time and O(1) space per adapter | Stops repeated calls to failing adapters, permits bounded recovery probes, and supports zero-downtime tier fallback. |
| [x] | `MetricsCollector` | Recording: O(1) amortized; percentile snapshot: O(W log W); storage: O(W + A) | Tracks bounded P50/P95/P99 latency and TTFT, tier/cache usage, errors, savings, and breaker state for operations dashboards. |
| [x] | `/metrics` Prometheus endpoint | Snapshot and exposition: O(W log W + A) | Publishes scrapeable latency, cache, tier, savings, error, and breaker metrics for production observability. |
| [x] | Docker Compose stack | N/A (declarative deployment configuration) | Runs ChronosMesh with Prometheus and optional Grafana, supporting reliable local and deployment verification. |
| [x] | GitHub Actions CI | O(test suite + Docker image build) | Runs tests and verifies the production image on pushes and pull requests to `main`, improving release confidence and adaptation velocity. |
| [x] | `ParetoEvaluator` | O(M*K) time; O(M) result space | Compares cost, latency, and accuracy independently, distinguishing strict Pareto winners from trade-offs and dominated candidates. |
| [x] | `ShadowRunner` | O(Q + R) orchestration, excluding adapter inference; O(1) aggregation space | Benchmarks champion and candidate on labeled prompts without changing live routing or cache state. |
| [x] | `BENCHMARKS.md` | O(H) ledger scan/append for H recorded rows | Preserves the champion baseline and a deduplicated history of Pareto-dominant upgrades. |
| [x] | Phase 4 live shadow panel | O(Q + R) orchestration, excluding adapter inference | Displays candidate-vs-champion cost, latency, and accuracy deltas with a Pareto verdict. |
| [x] | `.github/workflows/tech-radar.yml` Tech Radar auto-PR | O(M*Q*I) across M candidates, Q prompts, and average inference work I | Runs weekly or manually and opens a review PR only when a new candidate Pareto-dominates the champion. |

Here, `L` is prefix length, `P` is prompt length, `N` is the number of registered
workers, `M` is the total number of virtual ring tokens, `K` is the number
of tokens belonging to one node, `S` is system-prefix length, `D` is embedding
dimension, `T` is the number of model tiers, `W` is the bounded rolling sample
window, and `A` is the number of adapters. `cache_locality_hit` reports repeated
prefix-to-worker affinity; it is not direct KV-cache telemetry.

## Phase 1-3 vertical slices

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

Phase 3 adds per-adapter circuit breakers and bounded in-process observability.
The dashboard displays rolling latency and TTFT percentiles, adapter errors,
and breaker states, with `/api/chaos/toggle-failure` controls to test adapter
fallback. Query the detailed structured snapshot at `GET /api/metrics`, the
dashboard view at `GET /api/observability`, or Prometheus exposition at
`GET /metrics`; `/api/state` includes the detailed metrics snapshot for a
single-call dashboard refresh. TTFT is currently an adapter latency estimate
(zero for cache hits), not streamed-token telemetry.
The observability error rate measures failed adapter attempts over adapter
attempts; a request can still succeed through fallback.

```text
[Inference request] -> [CircuitBreaker] -> [Tier fallback]
          |                 |                  |
          +-----------------+------------------+
                            v
               [MetricsCollector: counters + bounded windows]
                         |                 |
                 [/api/metrics]       [/metrics Prometheus]
                         |
              [P95/P99 + TTFT dashboard]
```

## Phase 4: Self-Evolution Engine (Complete)

`ParetoEvaluator` compares each candidate with the champion across lower cost,
lower latency, and higher accuracy without hiding trade-offs in a single
weighted score. `ShadowRunner` executes both adapters against labeled prompts
outside production routing and caching, then produces measured profiles,
percentage deltas, and a verdict. The dashboard's Phase 4 panel lets you select
a mock candidate and inspect the side-by-side comparison and Pareto badge.

`BENCHMARKS.md` records the champion baseline and new Pareto winners. Run the
local tech radar from the repository root; the optional flag appends new,
previously unrecorded winners:

```powershell
python scripts/tech_radar.py
python scripts/tech_radar.py --write-ledger
```

The `.github/workflows/tech-radar.yml` workflow runs weekly or via
`workflow_dispatch`. When a candidate newly dominates the champion, it updates
the benchmark ledger and opens a pull request with the diff and verdict
summary; repeated runs and trade-offs do not create duplicate upgrade entries.

## Run

### Configure the GenAI API

The repository-root `.env` file is loaded by the API at startup and passed to
the ChronosMesh service by Docker Compose. Replace the `CHRONOS_API_KEY`
placeholder with your real Groq key; keep `.env` local and do not commit it.
While the placeholder is unchanged, the GenAI tier keeps using its simulated
adapter. With a valid key, the registry selects `OpenAICompatibleAdapter`,
which sends supported OpenAI-compatible chat-completion fields using
`CHRONOS_API_BASE` and `CHRONOS_MODEL`; `/api/health` and the dashboard badge
show the active provider. Restart the server after changing these values.

```powershell
python -m pip install -e ".[test]"
python -m pip install -r server/requirements.txt
python -m pytest -q
python tests/benchmarks/dsa_benchmarks.py
```

Start the live Phase 1-4 inspection API and open its interactive docs:

```powershell
uvicorn server.app:app --reload
```

Open `http://127.0.0.1:8000/` for the live dashboard or
`http://127.0.0.1:8000/docs` to inspect and exercise the API.
