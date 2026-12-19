# ChronosMesh Benchmark Ledger

ChronosMesh tracks model candidates against the current champion across cost,
latency, and accuracy. Shadow benchmarks use the same labeled prompts for both
models, leaving production routing untouched. A candidate is recorded as an
upgrade only when it is no worse on every objective and strictly better on at
least one; trade-offs remain visible in CLI output without changing this
Pareto-optimal upgrade ledger.

## Current Champion Baseline

These are the configured starting profile metrics. Shadow runs replace the
champion's latency and accuracy with measurements from the current benchmark
prompt set.

| Model | Tier | Cost / 1k tokens (USD) | Avg latency (ms) | Accuracy |
|---|---|---:|---:|---:|
| GenAI Champion v1 | genai | 0.020000 | 250.00 | 100.0% |

## Pareto Upgrade Ledger

| Timestamp | Module | Metric | Result |
|---|---|---|---|
| 2026-12-19 | ShadowRunner | Fast GenAI Candidate v2 vs GenAI Champion v1 | pareto_winner; cost -55.00%, latency -99.83%, accuracy +0.00% |

## DSA Microbenchmarks

| Timestamp | Module | Metric | Result |
|---|---|---|---|
| 2026-12-17 | LRU | 100,000 put/get operations | 0.0316s |
| 2026-12-17 | Priority heap | 10,000 pops | 0.0114s |
| 2026-12-17 | Consistent hash ring | 100,000 lookups | 0.0950s |

## Phase 4 Shadow Comparisons

`ShadowRunner` benchmarks champion and candidate adapters directly without
changing production routing or cache state. Each benchmark case includes a
prompt and expected output; accuracy is a deterministic, case- and
whitespace-normalized exact-match score. The tech-radar CLI evaluates each
configured candidate. Ledger rows are added only for new Pareto winners, so
repeated scheduled runs do not create duplicate upgrade entries.

Cost and latency deltas are relative to the champion (negative is better),
while positive accuracy deltas are better. A delta is `n/a` when the champion
baseline is zero and a finite percentage cannot be calculated.
