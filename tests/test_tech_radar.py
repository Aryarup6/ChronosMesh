from __future__ import annotations

from pathlib import Path

import pytest

from intelligence.evolution.evaluator import (
    BenchmarkResult,
    BenchmarkVerdict,
    ModelCandidate,
    ParetoEvaluator,
)
from scripts.tech_radar import append_new_pareto_winners


def _result(verdict: BenchmarkVerdict) -> BenchmarkResult:
    champion = ModelCandidate(
        name="Champion v1",
        tier="genai",
        cost_per_1k_tokens=0.02,
        avg_latency_ms=100.0,
        accuracy_score=0.9,
    )
    if verdict is BenchmarkVerdict.PARETO_WINNER:
        candidate = ModelCandidate(
            name="Candidate v2",
            tier="genai",
            cost_per_1k_tokens=0.01,
            avg_latency_ms=90.0,
            accuracy_score=0.9,
        )
    else:
        candidate = ModelCandidate(
            name="Candidate v2",
            tier="genai",
            cost_per_1k_tokens=0.01,
            avg_latency_ms=110.0,
            accuracy_score=0.9,
        )
    return ParetoEvaluator().compare(champion, candidate)


def _ledger(path: Path) -> None:
    path.write_text(
        "# Benchmark Ledger\n\n"
        "## Pareto Upgrade Ledger\n\n"
        "| Timestamp | Module | Metric | Result |\n"
        "|---|---|---|---|\n",
        encoding="utf-8",
    )


def test_tech_radar_appends_novel_pareto_winner_only(tmp_path: Path) -> None:
    ledger_path = tmp_path / "BENCHMARKS.md"
    _ledger(ledger_path)
    winner = _result(BenchmarkVerdict.PARETO_WINNER)
    trade_off = _result(BenchmarkVerdict.TRADE_OFF)

    added = append_new_pareto_winners(
        ledger_path,
        [trade_off, winner],
    )
    content = ledger_path.read_text(encoding="utf-8")

    assert added == [winner]
    assert "Candidate v2 vs Champion v1" in content
    assert "pareto_winner" in content
    assert "trade_off" not in content


def test_tech_radar_does_not_duplicate_a_recorded_winner(tmp_path: Path) -> None:
    ledger_path = tmp_path / "BENCHMARKS.md"
    _ledger(ledger_path)
    winner = _result(BenchmarkVerdict.PARETO_WINNER)

    first = append_new_pareto_winners(ledger_path, [winner])
    after_first = ledger_path.read_text(encoding="utf-8")
    second = append_new_pareto_winners(ledger_path, [winner])
    after_second = ledger_path.read_text(encoding="utf-8")

    assert len(first) == 1
    assert second == []
    assert after_second == after_first


def test_tech_radar_rejects_missing_ledger_section(tmp_path: Path) -> None:
    ledger_path = tmp_path / "BENCHMARKS.md"
    ledger_path.write_text("# Empty\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Pareto Upgrade Ledger"):
        append_new_pareto_winners(
            ledger_path,
            [_result(BenchmarkVerdict.PARETO_WINNER)],
        )
