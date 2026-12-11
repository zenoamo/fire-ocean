"""Stage 8: explicit uncertainty and contradiction accounting.

Scores here are transparent bookkeeping signals, not calibrated probabilities.
The module deliberately keeps evidence quantity, independence and conflict
visible instead of hiding them in a single opaque confidence value.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvidenceAssessment:
    evidence_count: int
    independent_sources: int
    contradiction_count: int
    confidence: float
    uncertainty: float
    status: str


def assess_evidence(
    *,
    evidence_count: int,
    independent_sources: int,
    contradiction_count: int = 0,
) -> EvidenceAssessment:
    """Return a conservative, explainable evidence assessment.

    This heuristic is a prioritization aid only.  It does not establish truth;
    source independence and evidence correctness must be assessed upstream.
    """
    if min(evidence_count, independent_sources, contradiction_count) < 0:
        raise ValueError("evidence counts cannot be negative")
    if independent_sources > evidence_count:
        raise ValueError("independent_sources cannot exceed evidence_count")

    if evidence_count == 0:
        confidence = 0.0
    else:
        # Repeated copies do not add the same weight as independent support.
        support = min(1.0, independent_sources / 3.0)
        conflict_penalty = min(1.0, contradiction_count / max(1, evidence_count))
        confidence = max(0.0, min(1.0, support * (1.0 - conflict_penalty)))

    uncertainty = 1.0 - confidence
    if contradiction_count:
        status = "contested"
    elif evidence_count == 0:
        status = "unknown"
    elif independent_sources == 0:
        status = "unsupported"
    elif confidence >= 0.66:
        status = "supported"
    else:
        status = "provisional"

    return EvidenceAssessment(
        evidence_count=evidence_count,
        independent_sources=independent_sources,
        contradiction_count=contradiction_count,
        confidence=confidence,
        uncertainty=uncertainty,
        status=status,
    )
