"""Stage 8: rank questions that could reduce uncertainty.

Discovery produces questions, not asserted facts.  A caller must obtain and
evaluate evidence before adding anything to the knowledge graph.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DiscoveryCandidate:
    subject: str
    relation: str
    context: str = ""
    uncertainty: float = 1.0
    expected_information_gain: float = 0.0
    reason: str = "unknown relation"

    def __post_init__(self) -> None:
        if not self.subject.strip() or not self.relation.strip():
            raise ValueError("subject and relation must be non-empty")
        if not 0.0 <= self.uncertainty <= 1.0:
            raise ValueError("uncertainty must be between 0 and 1")
        if not 0.0 <= self.expected_information_gain <= 1.0:
            raise ValueError("expected_information_gain must be between 0 and 1")

    @property
    def priority(self) -> float:
        """A transparent heuristic; not a probability or truth score."""
        return self.uncertainty * self.expected_information_gain


class DiscoveryQueue:
    """Deterministic, deduplicating queue for candidate observations."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, str, str], DiscoveryCandidate] = {}

    def add(self, candidate: DiscoveryCandidate) -> None:
        key = (candidate.subject, candidate.relation, candidate.context)
        current = self._items.get(key)
        if current is None or candidate.priority > current.priority:
            self._items[key] = candidate

    def next_candidates(self, *, limit: int = 10) -> list[DiscoveryCandidate]:
        if limit < 1:
            raise ValueError("limit must be positive")
        return sorted(
            self._items.values(),
            key=lambda item: (-item.priority, item.subject, item.relation, item.context),
        )[:limit]

    def discard(self, candidate: DiscoveryCandidate) -> None:
        self._items.pop((candidate.subject, candidate.relation, candidate.context), None)

    def __len__(self) -> int:
        return len(self._items)
