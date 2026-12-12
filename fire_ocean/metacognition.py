"""Evidence bookkeeping for metacognition.

Scores are transparent heuristics, not calibrated probabilities or truth
judgments. Source independence and evidence quality must be established by
the caller and remain auditable inputs.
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


def _count(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer")
    if value < 0:
        raise ValueError(f"{name} cannot be negative")
    return value


def assess_evidence(
    *,
    evidence_count: int,
    independent_sources: int,
    contradiction_count: int = 0,
) -> EvidenceAssessment:
    """Assess evidence coverage without claiming that evidence is true."""
    evidence_count = _count("evidence_count", evidence_count)
    independent_sources = _count("independent_sources", independent_sources)
    contradiction_count = _count("contradiction_count", contradiction_count)

    if independent_sources > evidence_count:
        raise ValueError("independent_sources cannot exceed evidence_count")
    if contradiction_count > evidence_count:
        raise ValueError("contradiction_count cannot exceed evidence_count")

    if evidence_count == 0:
        confidence = 0.0
    else:
        independent_support = min(1.0, independent_sources / 3.0)
        conflict_fraction = contradiction_count / evidence_count
        confidence = max(0.0, independent_support * (1.0 - conflict_fraction))

    uncertainty = 1.0 - confidence
    if contradiction_count:
        status = "contested"
    elif evidence_count == 0:
        status = "unknown"
    elif independent_sources == 0:
        status = "unsupported"
    elif confidence >= 2.0 / 3.0:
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
