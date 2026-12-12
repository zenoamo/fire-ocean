"""Persistent, deterministic queue of questions for Stage 8 discovery."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Protocol


class DiscoveryStore(Protocol):
    def upsert_discovery(
        self, *, subject: str, relation: str, context: str,
        uncertainty: float, information_gain: float, reason: str,
    ) -> None: ...
    def discovery_items(self) -> list[dict[str, object]]: ...
    def discard_discovery(self, *, subject: str, relation: str, context: str) -> None: ...


@dataclass(frozen=True)
class DiscoveryCandidate:
    subject: str
    relation: str
    context: str = ""
    uncertainty: float = 1.0
    expected_information_gain: float = 0.0
    reason: str = "unknown relation"

    def __post_init__(self) -> None:
        for name, value in (("subject", self.subject), ("relation", self.relation)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        if not isinstance(self.context, str) or not isinstance(self.reason, str):
            raise TypeError("context and reason must be strings")
        for name, value in (
            ("uncertainty", self.uncertainty),
            ("expected_information_gain", self.expected_information_gain),
        ):
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a finite number")
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be finite and between 0 and 1")

    @property
    def priority(self) -> float:
        """Transparent prioritization heuristic, not a probability."""
        return float(self.uncertainty) * float(self.expected_information_gain)


class DiscoveryQueue:
    """Deduplicating queue optionally persisted by an EpisodicMemory store."""

    def __init__(self, store: DiscoveryStore | None = None) -> None:
        self._store = store
        self._items: dict[tuple[str, str, str], DiscoveryCandidate] = {}
        if store is not None:
            for raw in store.discovery_items():
                item = DiscoveryCandidate(
                    subject=str(raw["subject"]),
                    relation=str(raw["relation"]),
                    context=str(raw["context"]),
                    uncertainty=float(raw["uncertainty"]),
                    expected_information_gain=float(raw["information_gain"]),
                    reason=str(raw["reason"]),
                )
                self._items[(item.subject, item.relation, item.context)] = item

    def add(self, candidate: DiscoveryCandidate) -> None:
        if not isinstance(candidate, DiscoveryCandidate):
            raise TypeError("candidate must be a DiscoveryCandidate")
        key = (candidate.subject, candidate.relation, candidate.context)
        current = self._items.get(key)
        if current is None or candidate.priority > current.priority:
            if self._store is not None:
                self._store.upsert_discovery(
                    subject=candidate.subject,
                    relation=candidate.relation,
                    context=candidate.context,
                    uncertainty=float(candidate.uncertainty),
                    information_gain=float(candidate.expected_information_gain),
                    reason=candidate.reason,
                )
            self._items[key] = candidate

    def next_candidates(self, *, limit: int = 10) -> list[DiscoveryCandidate]:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        return sorted(
            self._items.values(),
            key=lambda item: (-item.priority, item.subject, item.relation, item.context),
        )[:limit]

    def discard(self, candidate: DiscoveryCandidate) -> None:
        key = (candidate.subject, candidate.relation, candidate.context)
        if self._store is not None:
            self._store.discard_discovery(
                subject=key[0], relation=key[1], context=key[2]
            )
        self._items.pop(key, None)

    def __len__(self) -> int:
        return len(self._items)
