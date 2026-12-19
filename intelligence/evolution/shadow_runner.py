"""Run labeled model comparisons without changing live routing.

Problem:
  Measure a replacement model against the active champion on a fixed prompt
  set while keeping both results out of production routing and cache state.
Complexity:
  For Q prompts and total processed input/output length R, two adapters are
  invoked per prompt in O(Q + R) orchestration time; extra aggregation space
  is O(1), excluding the supplied benchmark prompt sequence.
Product metrics:
  Deterministic accuracy and measured latency/cost comparisons support Cost
  Reduction, TTFT / P99 Latency, and safe Adaptation Velocity.

ASCII:
  [Labeled prompts] -> [Champion adapter] --+
                     [Candidate adapter] ---+--> [ParetoEvaluator]
                                                  |
                                           [Markdown ledger row]
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from datetime import date
from time import perf_counter_ns
from typing import Any, Protocol

from intelligence.evolution.evaluator import (
    BenchmarkResult,
    ModelCandidate,
    ParetoEvaluator,
)


class ShadowInferenceAdapter(Protocol):
    """Minimal isolated inference contract used for benchmark-only execution."""

    async def infer(self, prompt: str, *, system_prefix: str = "") -> Any:
        ...


@dataclass(frozen=True, slots=True)
class BenchmarkPrompt:
    """Prompt and expected answer used by the deterministic exact-match scorer."""

    prompt: str
    expected_output: str

    def __post_init__(self) -> None:
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("benchmark prompt must be a non-empty string")
        if not isinstance(self.expected_output, str):
            raise ValueError("expected_output must be a string")


class ShadowRunner:
    """Run champion and candidate adapters directly, bypassing live routing.

    Each answer is normalized for case and whitespace and scored as an exact
    match against its benchmark reference. The runner never receives a router,
    registry, or cache, so it cannot change production placement or cached
    answers. Adapter errors propagate to the caller rather than being hidden.
    """

    def __init__(
        self,
        *,
        evaluator: ParetoEvaluator | None = None,
        clock_ns: Callable[[], int] | None = None,
    ) -> None:
        if evaluator is not None and not isinstance(evaluator, ParetoEvaluator):
            raise TypeError("evaluator must be a ParetoEvaluator")
        if clock_ns is not None and not callable(clock_ns):
            raise TypeError("clock_ns must be callable")
        self.evaluator = evaluator if evaluator is not None else ParetoEvaluator()
        self._clock_ns = clock_ns if clock_ns is not None else perf_counter_ns

    async def run(
        self,
        *,
        champion: ModelCandidate,
        champion_adapter: ShadowInferenceAdapter,
        candidate: ModelCandidate,
        candidate_adapter: ShadowInferenceAdapter,
        benchmark_prompts: Sequence[BenchmarkPrompt],
        system_prefix: str = "",
    ) -> BenchmarkResult:
        """Measure both adapters and replace profile latency/accuracy with results.

        The candidate profiles supply names, tiers, and declared token costs;
        measured average latency and exact-match accuracy replace their inputs.
        """
        if not isinstance(champion, ModelCandidate):
            raise TypeError("champion must be a ModelCandidate")
        if not isinstance(candidate, ModelCandidate):
            raise TypeError("candidate must be a ModelCandidate")
        if not isinstance(system_prefix, str):
            raise TypeError("system_prefix must be a string")
        if (
            isinstance(benchmark_prompts, (str, bytes))
            or not isinstance(benchmark_prompts, Sequence)
        ):
            raise TypeError("benchmark_prompts must be a sequence")
        if not benchmark_prompts:
            raise ValueError("at least one benchmark prompt is required")
        if any(not isinstance(item, BenchmarkPrompt) for item in benchmark_prompts):
            raise TypeError("each benchmark prompt must be a BenchmarkPrompt")

        champion_latency_total = 0.0
        candidate_latency_total = 0.0
        champion_correct = 0
        candidate_correct = 0

        for item in benchmark_prompts:
            champion_output, champion_latency = await self._infer_timed(
                champion_adapter,
                item.prompt,
                system_prefix,
            )
            candidate_output, candidate_latency = await self._infer_timed(
                candidate_adapter,
                item.prompt,
                system_prefix,
            )
            expected = self._normalize(item.expected_output)
            champion_correct += self._normalize(champion_output) == expected
            candidate_correct += self._normalize(candidate_output) == expected
            champion_latency_total += champion_latency
            candidate_latency_total += candidate_latency

        prompt_count = len(benchmark_prompts)
        measured_champion = replace(
            champion,
            avg_latency_ms=champion_latency_total / prompt_count,
            accuracy_score=champion_correct / prompt_count,
        )
        measured_candidate = replace(
            candidate,
            avg_latency_ms=candidate_latency_total / prompt_count,
            accuracy_score=candidate_correct / prompt_count,
        )
        return self.evaluator.compare(measured_champion, measured_candidate)

    async def _infer_timed(
        self,
        adapter: ShadowInferenceAdapter,
        prompt: str,
        system_prefix: str,
    ) -> tuple[str, float]:
        started = self._clock_ns()
        output = await adapter.infer(prompt, system_prefix=system_prefix)
        finished = self._clock_ns()
        if finished < started:
            raise RuntimeError("benchmark clock moved backwards")
        if not isinstance(output, str):
            raise TypeError("shadow benchmark adapters must return string outputs")
        latency_ms = (finished - started) / 1_000_000.0
        if not math.isfinite(latency_ms):
            raise RuntimeError("benchmark latency must be finite")
        return output, latency_ms

    @staticmethod
    def _normalize(value: str) -> str:
        return " ".join(value.split()).casefold()


class BenchmarksLedger:
    """Format shadow comparison results as rows for ``BENCHMARKS.md``."""

    @classmethod
    def format_row(
        cls,
        result: BenchmarkResult,
        *,
        timestamp: date | None = None,
    ) -> str:
        """Format one pipe-safe ledger row in O(L) time and O(L) space."""
        if not isinstance(result, BenchmarkResult):
            raise TypeError("result must be a BenchmarkResult")
        if timestamp is not None and not isinstance(timestamp, date):
            raise TypeError("timestamp must be a date")
        row_date = date.today() if timestamp is None else timestamp
        champion_name = cls._escape_cell(result.champion.name)
        candidate_name = cls._escape_cell(result.candidate.name)
        verdict = result.verdict.value
        metrics = (
            f"cost {cls._format_delta(result.cost_delta_pct)}, "
            f"latency {cls._format_delta(result.latency_delta_pct)}, "
            f"accuracy {cls._format_delta(result.accuracy_delta_pct)}"
        )
        return (
            f"| {row_date.strftime('%Y-%m-%d')} | ShadowRunner | "
            f"{candidate_name} vs {champion_name} | {verdict}; {metrics} |"
        )

    @staticmethod
    def _format_delta(value: float | None) -> str:
        return "n/a" if value is None else f"{value:+.2f}%"

    @staticmethod
    def _escape_cell(value: str) -> str:
        return (
            value.replace("\\", "\\\\")
            .replace("|", "\\|")
            .replace("\r", " ")
            .replace("\n", " ")
        )
