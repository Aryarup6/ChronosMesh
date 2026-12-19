"""Pareto comparison for model candidates and production champion selection.

Problem:
  Compare model quality, latency, and cost without collapsing their trade-offs
  into one arbitrary weighted score.
Complexity:
  Comparing M candidates across K objectives takes O(M*K) time and O(M)
  result space. Each candidate comparison uses O(K) time and O(1) space.
Product metrics:
  Pareto comparisons protect Cost Reduction and TTFT / P99 Latency while
  preserving accuracy; explicit trade-offs support safe Adaptation Velocity.

ASCII:
  [Champion] ----+
                +--> [cost, latency, accuracy] --> [Pareto verdict + deltas]
  [Candidates] -+
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum


class BenchmarkVerdict(str, Enum):
    """Outcome of comparing one candidate with the current champion."""

    PARETO_WINNER = "pareto_winner"
    TRADE_OFF = "trade_off"
    DOMINATED = "dominated"


@dataclass(frozen=True, slots=True)
class ModelCandidate:
    """A model profile measured across cost, latency, and accuracy."""

    name: str
    tier: str
    cost_per_1k_tokens: float
    avg_latency_ms: float
    accuracy_score: float

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if not isinstance(self.tier, str) or not self.tier.strip():
            raise ValueError("tier must be a non-empty string")
        self._validate_metric(
            self.cost_per_1k_tokens,
            "cost_per_1k_tokens",
        )
        self._validate_metric(self.avg_latency_ms, "avg_latency_ms")
        self._validate_metric(self.accuracy_score, "accuracy_score")
        if self.accuracy_score > 1.0:
            raise ValueError("accuracy_score must be between 0 and 1")

    @staticmethod
    def _validate_metric(value: float, name: str) -> None:
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"{name} must be a finite non-negative number")


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """Verdict and signed percentage changes for one candidate comparison."""

    champion: ModelCandidate
    candidate: ModelCandidate
    verdict: BenchmarkVerdict
    cost_delta_pct: float | None
    latency_delta_pct: float | None
    accuracy_delta_pct: float | None
    rationale: str

    @property
    def is_pareto_winner(self) -> bool:
        """Whether the candidate is no worse on all objectives and better on one."""
        return self.verdict is BenchmarkVerdict.PARETO_WINNER


class ParetoEvaluator:
    """Evaluate candidates without obscuring objective-by-objective trade-offs.

    A candidate is a Pareto winner when it is no worse than the champion on
    every objective and strictly better on at least one. A mixed set of wins
    and regressions is a trade-off; otherwise the candidate is dominated (or
    an exact tie). Percent deltas use the champion as baseline: lower cost and
    latency are negative deltas, while improved accuracy is positive. When a
    champion metric is zero, a nonzero candidate value has no finite percentage
    delta and is represented as ``None``.
    """

    def evaluate(
        self,
        champion: ModelCandidate,
        candidates: Sequence[ModelCandidate],
    ) -> tuple[BenchmarkResult, ...]:
        """Return one independent verdict per candidate in O(M*K) time."""
        if not isinstance(champion, ModelCandidate):
            raise TypeError("champion must be a ModelCandidate")
        if isinstance(candidates, (str, bytes)) or not isinstance(candidates, Sequence):
            raise TypeError("candidates must be a sequence of ModelCandidate values")
        if not candidates:
            raise ValueError("at least one candidate is required")
        return tuple(self.compare(champion, candidate) for candidate in candidates)

    def compare(
        self,
        champion: ModelCandidate,
        candidate: ModelCandidate,
    ) -> BenchmarkResult:
        """Compare a single candidate against the champion in O(K) time."""
        if not isinstance(champion, ModelCandidate):
            raise TypeError("champion must be a ModelCandidate")
        if not isinstance(candidate, ModelCandidate):
            raise TypeError("candidate must be a ModelCandidate")

        candidate_no_worse = (
            candidate.cost_per_1k_tokens <= champion.cost_per_1k_tokens
            and candidate.avg_latency_ms <= champion.avg_latency_ms
            and candidate.accuracy_score >= champion.accuracy_score
        )
        candidate_better = (
            candidate.cost_per_1k_tokens < champion.cost_per_1k_tokens
            or candidate.avg_latency_ms < champion.avg_latency_ms
            or candidate.accuracy_score > champion.accuracy_score
        )
        candidate_worse = (
            candidate.cost_per_1k_tokens > champion.cost_per_1k_tokens
            or candidate.avg_latency_ms > champion.avg_latency_ms
            or candidate.accuracy_score < champion.accuracy_score
        )

        if candidate_no_worse and candidate_better:
            verdict = BenchmarkVerdict.PARETO_WINNER
            rationale = (
                "Candidate is no worse on every objective and strictly better "
                "on at least one."
            )
        elif candidate_better and candidate_worse:
            verdict = BenchmarkVerdict.TRADE_OFF
            rationale = (
                "Candidate improves some objectives but regresses on others."
            )
        else:
            verdict = BenchmarkVerdict.DOMINATED
            rationale = (
                "Candidate does not improve the champion across the Pareto "
                "objectives."
            )

        return BenchmarkResult(
            champion=champion,
            candidate=candidate,
            verdict=verdict,
            cost_delta_pct=self._percent_delta(
                candidate.cost_per_1k_tokens,
                champion.cost_per_1k_tokens,
            ),
            latency_delta_pct=self._percent_delta(
                candidate.avg_latency_ms,
                champion.avg_latency_ms,
            ),
            accuracy_delta_pct=self._percent_delta(
                candidate.accuracy_score,
                champion.accuracy_score,
            ),
            rationale=rationale,
        )

    @staticmethod
    def _percent_delta(candidate_value: float, champion_value: float) -> float | None:
        if champion_value == 0:
            return 0.0 if candidate_value == 0 else None
        return (candidate_value - champion_value) / champion_value * 100.0
