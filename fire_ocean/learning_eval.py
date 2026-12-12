"""Paired evaluation gate for proposed learning changes."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence


@dataclass(frozen=True)
class EvaluationReport:
    sample_count: int
    baseline_accuracy: float
    candidate_accuracy: float
    delta: float
    accepted: bool
    reason: str
    candidate_wins: int = 0
    baseline_wins: int = 0
    ties: int = 0


def compare_predictions(
    expected: Sequence[object],
    baseline: Sequence[object],
    candidate: Sequence[object],
    *,
    minimum_samples: int = 10,
    allowed_regression: float = 0.0,
) -> EvaluationReport:
    """Compare paired predictions using accuracy and per-item win/loss counts.

    Acceptance means only that the candidate meets this explicit fixture gate.
    It does not establish statistical significance, generalization or deployment
    readiness. Keep evaluation data held out from candidate development.
    """
    if not isinstance(minimum_samples, int) or isinstance(minimum_samples, bool):
        raise TypeError("minimum_samples must be an integer")
    if minimum_samples < 1:
        raise ValueError("minimum_samples must be positive")
    if isinstance(allowed_regression, bool) or not isinstance(allowed_regression, (int, float)):
        raise TypeError("allowed_regression must be a finite number")
    if not math.isfinite(allowed_regression) or not 0.0 <= allowed_regression <= 1.0:
        raise ValueError("allowed_regression must be finite and between 0 and 1")
    if not all(hasattr(values, "__len__") and hasattr(values, "__iter__")
               for values in (expected, baseline, candidate)):
        raise TypeError("predictions must be finite sequences")
    if len(expected) != len(baseline) or len(expected) != len(candidate):
        raise ValueError("expected, baseline and candidate must have equal lengths")

    count = len(expected)
    if count == 0:
        return EvaluationReport(
            0, 0.0, 0.0, 0.0, False, "no evaluation samples"
        )

    baseline_correct = [actual == predicted for actual, predicted in zip(expected, baseline)]
    candidate_correct = [actual == predicted for actual, predicted in zip(expected, candidate)]
    baseline_accuracy = sum(baseline_correct) / count
    candidate_accuracy = sum(candidate_correct) / count
    candidate_wins = sum(
        new and not old for old, new in zip(baseline_correct, candidate_correct)
    )
    baseline_wins = sum(
        old and not new for old, new in zip(baseline_correct, candidate_correct)
    )
    ties = count - candidate_wins - baseline_wins
    delta = candidate_accuracy - baseline_accuracy

    if count < minimum_samples:
        accepted, reason = False, "insufficient evaluation samples"
    elif delta < -allowed_regression:
        accepted, reason = False, "candidate regresses beyond the allowed tolerance"
    else:
        accepted, reason = True, "candidate passed the configured non-regression gate"

    return EvaluationReport(
        sample_count=count,
        baseline_accuracy=baseline_accuracy,
        candidate_accuracy=candidate_accuracy,
        delta=delta,
        accepted=accepted,
        reason=reason,
        candidate_wins=candidate_wins,
        baseline_wins=baseline_wins,
        ties=ties,
    )
