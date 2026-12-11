"""Stage 8: orchestration for persistent, reviewable learning.

The coordinator records observations and ranks follow-up questions.  It does
not silently convert observations into facts or modify the existing graph.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .discovery import DiscoveryCandidate, DiscoveryQueue
from .learning_eval import EvaluationReport, compare_predictions
from .memory import Episode, EpisodicMemory
from .metacognition import EvidenceAssessment, assess_evidence


@dataclass(frozen=True)
class LearningCycleReport:
    episode: Episode
    assessment: EvidenceAssessment


class ContinualLearner:
    """A conservative Stage 8 shell around episodic memory and evaluation."""

    def __init__(self, memory_path: str | Path) -> None:
        self.memory = EpisodicMemory(memory_path)
        self.discovery = DiscoveryQueue()

    def observe(
        self,
        text: str,
        *,
        source: str,
        tags: Iterable[str] = (),
        evidence_count: int = 1,
        independent_sources: int = 1,
        contradiction_count: int = 0,
    ) -> LearningCycleReport:
        """Persist an observation and separately assess its evidence.

        The assessment is metadata for prioritization, not a truth verdict.
        """
        episode = self.memory.append(text, source=source, tags=tags)
        assessment = assess_evidence(
            evidence_count=evidence_count,
            independent_sources=independent_sources,
            contradiction_count=contradiction_count,
        )
        return LearningCycleReport(episode=episode, assessment=assessment)

    def ask_about(
        self,
        subject: str,
        relation: str,
        *,
        context: str = "",
        uncertainty: float = 1.0,
        expected_information_gain: float = 0.5,
        reason: str = "unknown relation",
    ) -> DiscoveryCandidate:
        candidate = DiscoveryCandidate(
            subject=subject,
            relation=relation,
            context=context,
            uncertainty=uncertainty,
            expected_information_gain=expected_information_gain,
            reason=reason,
        )
        self.discovery.add(candidate)
        return candidate

    def evaluate_change(
        self,
        expected: list[str],
        baseline: list[str],
        candidate: list[str],
        *,
        minimum_samples: int = 10,
        allowed_regression: float = 0.0,
    ) -> EvaluationReport:
        """Evaluate a proposed change; never deploy it automatically."""
        return compare_predictions(
            expected,
            baseline,
            candidate,
            minimum_samples=minimum_samples,
            allowed_regression=allowed_regression,
        )
