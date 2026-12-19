from __future__ import annotations

from collections.abc import Sequence
from datetime import date

import pytest

from core.registry.registry import PluginRegistry
from intelligence.evolution.evaluator import (
    BenchmarkResult,
    BenchmarkVerdict,
    ModelCandidate,
    ParetoEvaluator,
)
from intelligence.evolution.shadow_runner import (
    BenchmarkPrompt,
    BenchmarksLedger,
    ShadowRunner,
)


def candidate(
    name: str,
    *,
    cost: float,
    latency: float,
    accuracy: float,
) -> ModelCandidate:
    return ModelCandidate(
        name=name,
        tier="test",
        cost_per_1k_tokens=cost,
        avg_latency_ms=latency,
        accuracy_score=accuracy,
    )


def test_pareto_evaluator_identifies_strict_candidate_dominance() -> None:
    champion = candidate(
        "champion-v1",
        cost=0.02,
        latency=100.0,
        accuracy=0.8,
    )
    candidate_model = candidate(
        "candidate-v2",
        cost=0.016,
        latency=90.0,
        accuracy=0.9,
    )

    result = ParetoEvaluator().evaluate(champion, [candidate_model])[0]

    assert result.verdict is BenchmarkVerdict.PARETO_WINNER
    assert result.is_pareto_winner
    assert result.cost_delta_pct == pytest.approx(-20.0)
    assert result.latency_delta_pct == pytest.approx(-10.0)
    assert result.accuracy_delta_pct == pytest.approx(12.5)


def test_pareto_evaluator_identifies_trade_off_and_dominated_candidates() -> None:
    champion = candidate(
        "champion-v1",
        cost=0.02,
        latency=100.0,
        accuracy=0.8,
    )
    trade_off = candidate(
        "trade-off",
        cost=0.01,
        latency=120.0,
        accuracy=0.85,
    )
    dominated = candidate(
        "dominated",
        cost=0.03,
        latency=150.0,
        accuracy=0.7,
    )

    trade_off_result, dominated_result = ParetoEvaluator().evaluate(
        champion,
        [trade_off, dominated],
    )

    assert trade_off_result.verdict is BenchmarkVerdict.TRADE_OFF
    assert not trade_off_result.is_pareto_winner
    assert dominated_result.verdict is BenchmarkVerdict.DOMINATED
    assert not dominated_result.is_pareto_winner


def test_pareto_evaluator_handles_zero_baselines_and_exact_ties() -> None:
    champion = candidate("free", cost=0.0, latency=10.0, accuracy=0.0)
    tied = candidate("same", cost=0.0, latency=10.0, accuracy=0.0)
    improved = candidate("better", cost=0.0, latency=9.0, accuracy=0.5)

    tied_result, improved_result = ParetoEvaluator().evaluate(
        champion,
        [tied, improved],
    )

    assert tied_result.verdict is BenchmarkVerdict.DOMINATED
    assert tied_result.cost_delta_pct == 0.0
    assert improved_result.verdict is BenchmarkVerdict.PARETO_WINNER
    assert improved_result.accuracy_delta_pct is None


class FakeAdapter:
    def __init__(self, outputs: Sequence[str]) -> None:
        self.outputs = iter(outputs)
        self.calls: list[tuple[str, str]] = []

    async def infer(self, prompt: str, *, system_prefix: str = "") -> str:
        self.calls.append((prompt, system_prefix))
        return next(self.outputs)


class StepClock:
    def __init__(self, values: Sequence[int]) -> None:
        self.values = iter(values)

    def __call__(self) -> int:
        return next(self.values)


@pytest.mark.asyncio
async def test_shadow_runner_scores_without_touching_production_routing() -> None:
    champion_adapter = FakeAdapter(["answer one", "wrong"])
    candidate_adapter = FakeAdapter(["answer one", "answer two"])
    production_adapter = FakeAdapter(["production response"])
    registry = PluginRegistry()
    registry.register("model", "production", production_adapter)
    production_plugins_before = registry.list_plugins("model")
    runner = ShadowRunner(
        clock_ns=StepClock(
            [
                0,
                8_000_000,
                10_000_000,
                13_000_000,
                20_000_000,
                28_000_000,
                30_000_000,
                33_000_000,
            ]
        )
    )

    result = await runner.run(
        champion=candidate(
            "champion-v1",
            cost=0.02,
            latency=999.0,
            accuracy=0.0,
        ),
        champion_adapter=champion_adapter,
        candidate=candidate(
            "candidate-v2",
            cost=0.01,
            latency=999.0,
            accuracy=0.0,
        ),
        candidate_adapter=candidate_adapter,
        benchmark_prompts=[
            BenchmarkPrompt("question one", "answer one"),
            BenchmarkPrompt("question two", "answer two"),
        ],
    )

    assert result.verdict is BenchmarkVerdict.PARETO_WINNER
    assert result.champion.avg_latency_ms == pytest.approx(8.0)
    assert result.candidate.avg_latency_ms == pytest.approx(3.0)
    assert result.champion.accuracy_score == 0.5
    assert result.candidate.accuracy_score == 1.0
    expected_calls = [
        ("question one", ""),
        ("question two", ""),
    ]
    assert champion_adapter.calls == expected_calls
    assert candidate_adapter.calls == expected_calls
    assert registry.list_plugins("model") == production_plugins_before
    assert registry.get("model", "production") is production_adapter
    assert production_adapter.calls == []


def test_benchmarks_ledger_formats_a_markdown_comparison_row() -> None:
    result = ParetoEvaluator().compare(
        candidate(
            "champion-v1",
            cost=0.02,
            latency=100.0,
            accuracy=0.8,
        ),
        candidate(
            "candidate-v2",
            cost=0.016,
            latency=90.0,
            accuracy=0.9,
        ),
    )

    row = BenchmarksLedger.format_row(
        result,
        timestamp=date(2026, 12, 19),
    )

    assert row == (
        "| 2026-12-19 | ShadowRunner | candidate-v2 vs champion-v1 | "
        "pareto_winner; cost -20.00%, latency -10.00%, accuracy +12.50% |"
    )


def test_benchmarks_ledger_escapes_markdown_cell_delimiters() -> None:
    result: BenchmarkResult = ParetoEvaluator().compare(
        candidate("champion|v1", cost=1.0, latency=10.0, accuracy=0.5),
        candidate("candidate|v2", cost=2.0, latency=11.0, accuracy=0.4),
    )

    row = BenchmarksLedger.format_row(
        result,
        timestamp=date(2026, 12, 19),
    )

    assert "candidate\\|v2 vs champion\\|v1" in row
    assert row.startswith("| 2026-12-19 |")
