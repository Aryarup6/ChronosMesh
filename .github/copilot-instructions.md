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
