# Copilot Instructions

Before making any change in this repository, always read the root
[`VISION.md`](../VISION.md). Use it to understand the product direction and
keep implementation choices aligned with ChronosMesh as the vendor-neutral
"Autopilot for AI Inference."

## Core engineering rules

- **Use strict abstract interfaces.** Keep core orchestration independent of
  concrete models and providers. Do not hardcode a model, provider, or
  vendor-specific behavior into shared core logic; expose replaceable
  contracts instead.
- **Make algorithms educational.** Add clear docstrings explaining the
  problem, data structure or algorithm, trade-offs, and Big-O time and space
  complexity. Include a small ASCII diagram showing the relevant data flow or
  structure.
- **Tie every module to a product metric.** State which concrete North-Star
  metric in `VISION.md` a module supports and how its behavior can affect that
  metric. Do not add modules without a clear product outcome.
- **Deliver one vertical slice at a time.** Add focused tests for behavior and
  edge cases, preserve existing contracts, and run the relevant test suite
  before considering the slice complete.

## Live Visual Verification Rule

Every completed phase must expose a live endpoint in `server/app.py` and a
corresponding interactive panel/tab in `server/static/index.html` so the build
can be visually verified in the browser before moving to the next phase:

- **Phase 1:** RadixTrie prefix manager, ConsistentHashRing node add/remove,
  and live routing simulator.
- **Phase 2:** Multi-tier AI cascading view (ML -> DL -> GenAI), semantic cache
  hit/miss counter, and live cost-savings estimator.
- **Phase 3:** Embedded Prometheus/OpenTelemetry metrics snapshot (P95/P99
  latency, TTFT, circuit-breaker status).
- **Phase 4:** Shadow-mode comparison panel (champion vs. candidate model
  benchmark diff & Pareto winner badge).
