"""Run configured shadow comparisons and record novel Pareto upgrades.

Problem:
  Surface model improvements without allowing benchmark runs to alter live
  routing or to flood the ledger with repeated candidate entries.
Complexity:
  For M candidates, Q benchmark prompts, and average adapter inference cost I,
  this CLI performs O(M*Q*I) work and uses O(M) result space.
Product metrics:
  Measured cost, latency, and accuracy comparisons support Cost Reduction,
  TTFT / P99 Latency, and Adaptation Velocity.

ASCII:
  [Configured candidates] -> [ShadowRunner] -> [Pareto verdicts]
                                                  |
                                    [new winners -> BENCHMARKS.md]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from collections.abc import Sequence
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from intelligence.evolution.evaluator import (  # noqa: E402
    BenchmarkResult,
    BenchmarkVerdict,
)
from intelligence.evolution.shadow_runner import BenchmarksLedger  # noqa: E402
from server.app import Phase1Runtime  # noqa: E402

BENCHMARKS_PATH = REPOSITORY_ROOT / "BENCHMARKS.md"
LEDGER_SECTION = "## Pareto Upgrade Ledger"
LEDGER_HEADER = "| Timestamp | Module | Metric | Result |"


async def run_configured_benchmarks() -> list[tuple[str, BenchmarkResult]]:
    """Run each configured candidate through the runtime's isolated runner."""
    runtime = Phase1Runtime()
    results: list[tuple[str, BenchmarkResult]] = []
    for candidate_id, (candidate, adapter) in runtime.evolution_candidates.items():
        result = await runtime.shadow_runner.run(
            champion=runtime.evolution_champion,
            champion_adapter=runtime.evolution_champion_adapter,
            candidate=candidate,
            candidate_adapter=adapter,
            benchmark_prompts=runtime.evolution_prompts,
        )
        results.append((candidate_id, result))
    return results


def append_new_pareto_winners(
    path: Path,
    results: Sequence[BenchmarkResult],
) -> list[BenchmarkResult]:
    """Append unrecorded Pareto winners to the dedicated ledger table.

    Uniqueness is based on candidate/champion names already present in the
    human-readable ledger. Non-winning results are deliberately not persisted
    as upgrades.
    """
    content = path.read_text(encoding="utf-8")
    lines = content.splitlines()
    try:
        section_index = lines.index(LEDGER_SECTION)
        header_index = lines.index(LEDGER_HEADER, section_index + 1)
    except ValueError as exc:
        raise ValueError(
            f"{path} must contain the '{LEDGER_SECTION}' table"
        ) from exc

    separator_index = header_index + 1
    if separator_index >= len(lines) or not lines[separator_index].startswith("|---"):
        raise ValueError("Pareto upgrade ledger is missing its table separator")

    insert_index = separator_index + 1
    while insert_index < len(lines) and lines[insert_index].startswith("|"):
        insert_index += 1

    added: list[BenchmarkResult] = []
    new_rows: list[str] = []
    for result in results:
        if result.verdict is not BenchmarkVerdict.PARETO_WINNER:
            continue
        duplicate_marker = (
            f"| {result.candidate.name} vs {result.champion.name} |"
        )
        if any(duplicate_marker in line for line in lines):
            continue
        new_rows.append(BenchmarksLedger.format_row(result))
        lines.insert(insert_index + len(new_rows) - 1, new_rows[-1])
        added.append(result)

    if new_rows:
        path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return added


def _format_delta(value: float | None) -> str:
    return "n/a" if value is None else f"{value:+.2f}%"


def _format_result(candidate_id: str, result: BenchmarkResult) -> str:
    return (
        f"{candidate_id}: {result.verdict.value}; "
        f"cost {_format_delta(result.cost_delta_pct)}, "
        f"latency {_format_delta(result.latency_delta_pct)}, "
        f"accuracy {_format_delta(result.accuracy_delta_pct)}"
    )


def _write_github_outputs(added: Sequence[BenchmarkResult]) -> None:
    output_path = os.environ.get("GITHUB_OUTPUT")
    if not output_path:
        return
    summary = "; ".join(
        _format_result(result.candidate.name, result) for result in added
    )
    if not summary:
        summary = "No new Pareto-dominant candidates."
    with Path(output_path).open("a", encoding="utf-8") as output:
        output.write(f"has_updates={'true' if added else 'false'}\n")
        output.write(f"verdict_summary={summary}\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark configured model candidates in isolated shadow mode."
    )
    parser.add_argument(
        "--write-ledger",
        action="store_true",
        help="append new Pareto winners to BENCHMARKS.md",
    )
    args = parser.parse_args(argv)

    results = asyncio.run(run_configured_benchmarks())
    for candidate_id, result in results:
        print(_format_result(candidate_id, result))

    added: list[BenchmarkResult] = []
    if args.write_ledger:
        added = append_new_pareto_winners(
            BENCHMARKS_PATH,
            [result for _, result in results],
        )
        if added:
            print(f"Recorded {len(added)} new Pareto upgrade(s) in {BENCHMARKS_PATH}")
        else:
            print("No new Pareto-dominant candidates to record.")

    _write_github_outputs(added)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
