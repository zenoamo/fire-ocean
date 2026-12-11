"""Stage 8: compare candidate learning against a frozen baseline."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class EvaluationReport:
    sample_count: int
    baseline_accuracy: float
    candidate_accuracy: float
    delta: float
    accepted: bool
    reason: str


def compare_predictions(
    expected: Sequence[str],
    baseline: Sequence[str],
    candidate: Sequence[str],
    *,
    minimum_samples: int = 10,
    allowed_regression: float = 0.0,
) -> EvaluationReport:
    """Evaluate paired predictions; reject length mismatches and small samples.

    Acceptance means only that the candidate met this metric gate.  It does
    not authorize deployment or prove general improvement.
    """
    if len(expected) != len(baseline) or len(expected) != len(candidate):
        raise ValueError("expected, baseline and candidate must have equal lengths")
    if minimum_samples < 1:
        raise ValueError("minimum_samples must be positive")
    if allowed_regression < 0.0:
        raise ValueError("allowed_regression cannot be negative")

    count = len(expected)
    if count == 0:
        return EvaluationReport(0, 0.0, 0.0, 0.0, False, "no evaluation samples")

    baseline_accuracy = sum(a == b for a, b in zip(expected, baseline)) / count
    candidate_accuracy = sum(a == b for a, b in zip(expected, candidate)) / count
    delta = candidate_accuracy - baseline_accuracy

    if count < minimum_samples:
        accepted, reason = False, "insufficient evaluation samples"
    elif delta < -allowed_regression:
        accepted, reason = False, "candidate regresses beyond the allowed tolerance"
    else:
        accepted, reason = True, "candidate passed the paired accuracy gate"

    return EvaluationReport(
        sample_count=count,
        baseline_accuracy=baseline_accuracy,
        candidate_accuracy=candidate_accuracy,
        delta=delta,
        accepted=accepted,
        reason=reason,
    )
