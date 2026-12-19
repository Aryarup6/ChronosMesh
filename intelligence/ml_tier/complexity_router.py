"""Fast prompt-complexity scoring for cost-aware model-tier selection.

Problem:
  Sending every prompt to a frontier model creates an avoidable AI Inference
  Tax. A deterministic feature scorer directs simple work to cheaper tiers.
Complexity:
  For prompt length P and system-prefix length S, prediction is O(P + S)
  time and O(1) additional space.
Product metrics:
  The selected tier directly targets Cost Reduction and Adaptation Velocity;
  deterministic scoring keeps routing fast enough to protect TTFT.

ASCII:
  [prompt + system prefix] -> [length / code / reasoning / steps]
                            -> [linear score] -> ML | DL | GenAI
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

ModelTier = Literal["ml", "dl", "genai"]


@dataclass(frozen=True, slots=True)
class RoutingPrediction:
    """Complexity score, recommended model tier, and human-readable rationale."""

    complexity_score: float
    recommended_tier: ModelTier
    rationale: str


class ComplexityRouter:
    """Score prompt structure with a small, explainable linear heuristic."""

    _CODE_CUES = (
        "```",
        "def ",
        "class ",
        "code",
        "function ",
        "import ",
        "implementation",
        "python",
        "select ",
        "async ",
        "stack trace",
        "compile",
    )
    _REASONING_CUES = (
        "analy",
        "compare",
        "derive",
        "evaluate",
        "explain",
        "justify",
        "prove",
        "reason",
        "trade-off",
        "tradeoff",
    )
    _MULTI_STEP_CUES = (
        "step by step",
        "step-by-step",
        "first,",
        "then,",
        "finally",
        "multiple steps",
        "all of the following",
    )
    _PREFIX_INSTRUCTION_CUES = (
        "constraints",
        "must ",
        "never ",
        "always ",
        "format",
        "persona",
    )

    def __init__(
        self,
        *,
        ml_threshold: float = 0.32,
        dl_threshold: float = 0.66,
    ) -> None:
        if not 0.0 <= ml_threshold < dl_threshold <= 1.0:
            raise ValueError("thresholds must satisfy 0 <= ml < dl <= 1")
        self.ml_threshold = ml_threshold
        self.dl_threshold = dl_threshold

    def predict(
        self, prompt: str, system_prefix: str = ""
    ) -> RoutingPrediction:
        """Return a bounded complexity score and its least-cost capable tier."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if not isinstance(system_prefix, str):
            raise ValueError("system_prefix must be a string")

        normalized_prompt = prompt.casefold()
        normalized_prefix = system_prefix.casefold()
        prompt_length = min(len(prompt) / 1200.0, 1.0) * 0.25

        code_count = sum(cue in normalized_prompt for cue in self._CODE_CUES)
        code_score = min(code_count * 0.11, 0.30)
        reasoning_count = sum(
            cue in normalized_prompt for cue in self._REASONING_CUES
        )
        reasoning_score = min(reasoning_count * 0.11, 0.30)
        step_count = sum(cue in normalized_prompt for cue in self._MULTI_STEP_CUES)
        multi_step_score = min(step_count * 0.10, 0.20)

        prefix_length_score = min(len(system_prefix) / 500.0, 1.0) * 0.08
        prefix_instruction_count = sum(
            cue in normalized_prefix for cue in self._PREFIX_INSTRUCTION_CUES
        )
        prefix_instruction_score = min(prefix_instruction_count * 0.025, 0.08)

        score = min(
            1.0,
            0.04
            + prompt_length
            + code_score
            + reasoning_score
            + multi_step_score
            + prefix_length_score
            + prefix_instruction_score,
        )
        if score < self.ml_threshold:
            tier: ModelTier = "ml"
        elif score < self.dl_threshold:
            tier = "dl"
        else:
            tier = "genai"

        signals = ["baseline"]
        if prompt_length:
            signals.append("prompt length")
        if code_count:
            signals.append(f"{code_count} code cue(s)")
        if reasoning_count:
            signals.append(f"{reasoning_count} reasoning cue(s)")
        if step_count:
            signals.append(f"{step_count} multi-step cue(s)")
        if prefix_length_score or prefix_instruction_score:
            signals.append("system-prefix complexity")
        rationale = (
            f"Score {score:.2f} from {', '.join(signals)}; "
            f"{tier.upper()} is the least-cost tier for this complexity."
        )
        return RoutingPrediction(
            complexity_score=round(score, 4),
            recommended_tier=tier,
            rationale=rationale,
        )
