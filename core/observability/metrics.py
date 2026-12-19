"""Bounded in-process metrics with Prometheus text exposition.

Problem:
  Surface latency, cache, tier, error, and breaker behavior without coupling
  core inference to a monitoring vendor or an external metrics service.
Complexity:
  Recording a request/error/breaker state is O(1) amortized. Rolling storage is
  O(W + T + A), where W is the fixed latency window, T is the tier count, and
  A is the number of adapters. Percentile calculation is O(W log W).
Product metrics:
  P95/P99 latency and TTFT support the TTFT / P99 Latency North-Star metric;
  breaker/error telemetry makes Zero-Downtime Reliability measurable.

ASCII:
  [request] -> [counters + bounded latency deque] -> [percentiles]
                         |                         -> [Prometheus text]
                 [adapter breaker snapshots]
"""

from __future__ import annotations

import math
from collections import Counter, deque
from collections.abc import Mapping
from threading import RLock
from typing import Any, Literal

Tier = Literal["ml", "dl", "genai"]
CacheTier = Literal["exact", "semantic", "miss"]
_TIERS: tuple[Tier, ...] = ("ml", "dl", "genai")
_CACHE_TIERS: tuple[CacheTier, ...] = ("exact", "semantic", "miss")
_BREAKER_STATES = ("closed", "open", "half_open")


class MetricsCollector:
    """Thread-safe counter collection with a fixed-size rolling sample window."""

    def __init__(self, window_size: int = 1024) -> None:
        if (
            not isinstance(window_size, int)
            or isinstance(window_size, bool)
            or window_size <= 0
        ):
            raise ValueError("window_size must be a positive integer")
        self.window_size = window_size
        self._requests_by_tier: Counter[str] = Counter(
            {tier: 0 for tier in _TIERS}
        )
        self._cache_requests_by_tier: Counter[str] = Counter(
            {tier: 0 for tier in _CACHE_TIERS}
        )
        self._latencies_ms: deque[float] = deque(maxlen=window_size)
        self._ttft_ms: deque[float] = deque(maxlen=window_size)
        self._error_counts: Counter[str] = Counter()
        self._error_types: Counter[tuple[str, str]] = Counter()
        self._circuit_breakers: dict[str, dict[str, Any]] = {}
        self._total_savings_usd = 0.0
        self._lock = RLock()

    def record_request(
        self,
        *,
        tier: Tier,
        cache_tier: CacheTier,
        latency_ms: float,
        ttft_ms: float | None = None,
        savings_usd: float = 0.0,
    ) -> None:
        """Record one resolved request and its bounded latency samples; O(1)."""
        if tier not in _TIERS:
            raise ValueError("tier must be ml, dl, or genai")
        if cache_tier not in _CACHE_TIERS:
            raise ValueError("cache_tier must be exact, semantic, or miss")
        latency = self._finite_non_negative(latency_ms, "latency_ms")
        ttft = (
            latency
            if ttft_ms is None
            else self._finite_non_negative(ttft_ms, "ttft_ms")
        )
        savings = self._finite_non_negative(savings_usd, "savings_usd")
        with self._lock:
            self._requests_by_tier[tier] += 1
            self._cache_requests_by_tier[cache_tier] += 1
            self._latencies_ms.append(latency)
            self._ttft_ms.append(ttft)
            self._total_savings_usd += savings

    def record_error(
        self, adapter_id: str, *, error_type: str = "adapter_error"
    ) -> None:
        """Increment an adapter error counter; O(1) average."""
        self._require_label(adapter_id, "adapter_id")
        self._require_label(error_type, "error_type")
        with self._lock:
            self._error_counts[adapter_id] += 1
            self._error_types[(adapter_id, error_type)] += 1

    def record_circuit_breaker(
        self,
        adapter_id: str,
        snapshot: Mapping[str, Any],
    ) -> None:
        """Replace one adapter's latest breaker snapshot; O(1) average."""
        self._require_label(adapter_id, "adapter_id")
        state = snapshot.get("state")
        if state not in _BREAKER_STATES:
            raise ValueError("breaker state must be closed, open, or half_open")
        with self._lock:
            self._circuit_breakers[adapter_id] = dict(snapshot)

    def snapshot(self) -> dict[str, Any]:
        """Return counters, rolling percentiles, errors, and breaker states."""
        with self._lock:
            latencies = tuple(self._latencies_ms)
            ttft_samples = tuple(self._ttft_ms)
            errors_by_type: dict[str, dict[str, int]] = {}
            for (adapter_id, error_type), count in self._error_types.items():
                errors_by_type.setdefault(adapter_id, {})[error_type] = count
            return {
                "requests_by_tier": dict(self._requests_by_tier),
                "cache_requests_by_tier": dict(self._cache_requests_by_tier),
                "p50_ms": self._percentile(latencies, 0.50),
                "p95_ms": self._percentile(latencies, 0.95),
                "p99_ms": self._percentile(latencies, 0.99),
                "ttft_p50_ms": self._percentile(ttft_samples, 0.50),
                "ttft_p95_ms": self._percentile(ttft_samples, 0.95),
                "ttft_p99_ms": self._percentile(ttft_samples, 0.99),
                "latency_sample_count": len(latencies),
                "ttft_sample_count": len(ttft_samples),
                "error_counts": dict(self._error_counts),
                "error_counts_by_type": errors_by_type,
                "circuit_breakers": {
                    adapter_id: dict(state)
                    for adapter_id, state in self._circuit_breakers.items()
                },
                "total_savings_usd": self._total_savings_usd,
            }

    def to_prometheus(self) -> str:
        """Render current metrics in Prometheus text exposition format."""
        current = self.snapshot()
        lines = [
            "# HELP chronos_requests_total Resolved ChronosMesh requests by tier.",
            "# TYPE chronos_requests_total counter",
        ]
        for tier in _TIERS:
            lines.append(
                f'chronos_requests_total{{tier="{tier}"}} '
                f'{current["requests_by_tier"][tier]}'
            )

        lines.extend(
            [
                "# HELP chronos_cache_requests_total Cache lookups by result tier.",
                "# TYPE chronos_cache_requests_total counter",
            ]
        )
        for cache_tier in _CACHE_TIERS:
            lines.append(
                f'chronos_cache_requests_total{{cache_tier="{cache_tier}"}} '
                f'{current["cache_requests_by_tier"][cache_tier]}'
            )

        lines.extend(
            [
                "# HELP chronos_cache_hits_total Exact and semantic cache hits.",
                "# TYPE chronos_cache_hits_total counter",
            ]
        )
        for cache_tier in ("exact", "semantic"):
            lines.append(
                f'chronos_cache_hits_total{{cache_tier="{cache_tier}"}} '
                f'{current["cache_requests_by_tier"][cache_tier]}'
            )
        lines.extend(
            [
                "# HELP chronos_cache_misses_total Cache misses.",
                "# TYPE chronos_cache_misses_total counter",
                "chronos_cache_misses_total "
                f'{current["cache_requests_by_tier"]["miss"]}',
                "# HELP chronos_latency_ms Rolling request latency percentiles.",
                "# TYPE chronos_latency_ms gauge",
            ]
        )
        for quantile in ("p50", "p95", "p99"):
            lines.append(
                f'chronos_latency_ms{{quantile="{quantile}"}} '
                f'{self._number(current[f"{quantile}_ms"])}'
            )

        lines.extend(
            [
                "# HELP chronos_ttft_ms Rolling time-to-first-token percentiles.",
                "# TYPE chronos_ttft_ms gauge",
            ]
        )
        for quantile in ("p50", "p95", "p99"):
            lines.append(
                f'chronos_ttft_ms{{quantile="{quantile}"}} '
                f'{self._number(current[f"ttft_{quantile}_ms"])}'
            )

        lines.extend(
            [
                "# HELP chronos_savings_usd_total Estimated cumulative savings.",
                "# TYPE chronos_savings_usd_total counter",
                "chronos_savings_usd_total "
                f'{self._number(current["total_savings_usd"])}',
                "# HELP chronos_adapter_errors_total Adapter errors.",
                "# TYPE chronos_adapter_errors_total counter",
            ]
        )
        for adapter_id, count in sorted(current["error_counts"].items()):
            lines.append(
                "chronos_adapter_errors_total"
                f'{{adapter="{self._escape_label(adapter_id)}"}} {count}'
            )

        lines.extend(
            [
                "# HELP chronos_circuit_breaker_state Current adapter breaker state.",
                "# TYPE chronos_circuit_breaker_state gauge",
            ]
        )
        for adapter_id, breaker in sorted(current["circuit_breakers"].items()):
            state = breaker["state"]
            for candidate_state in _BREAKER_STATES:
                value = 1 if state == candidate_state else 0
                lines.append(
                    "chronos_circuit_breaker_state"
                    f'{{adapter="{self._escape_label(adapter_id)}",'
                    f'state="{candidate_state}"}} {value}'
                )
        return "\n".join(lines) + "\n"

    @staticmethod
    def _percentile(samples: tuple[float, ...], fraction: float) -> float:
        if not samples:
            return 0.0
        ordered = sorted(samples)
        rank = fraction * (len(ordered) - 1)
        lower = math.floor(rank)
        upper = math.ceil(rank)
        if lower == upper:
            return ordered[lower]
        weight = rank - lower
        return ordered[lower] + (ordered[upper] - ordered[lower]) * weight

    @staticmethod
    def _finite_non_negative(value: float, name: str) -> float:
        try:
            numeric = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite non-negative number") from exc
        if not math.isfinite(numeric) or numeric < 0:
            raise ValueError(f"{name} must be a finite non-negative number")
        return numeric

    @staticmethod
    def _require_label(value: str, name: str) -> None:
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} must be a non-empty string")

    @staticmethod
    def _escape_label(value: str) -> str:
        return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')

    @staticmethod
    def _number(value: float) -> str:
        return format(value, ".12g")
