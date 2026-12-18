"""RCS-style symbolic relation graph.

Adapted in spirit from Koi's RCS Engine (relation.py / backward.py):
relations record observed structure and deliberately do **not** claim
causation.  Backward search returns candidate explanation paths whose
scores rank candidates; they are not reverse probabilities and
``causal_claim`` is always False.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass

from .sanitize import has_dangerous_chars

# Identity fields come from untrusted extraction/UI input; cap
# them so one hostile page cannot plant megabyte-sized entities
# that every later render/sort has to carry.
MAX_TRIPLE_FIELD_CHARS = 2000


@dataclass(frozen=True)
class Triple:
    subject: str
    relation: str
    obj: str
    inferred: bool = False
    confidence: float = 1.0

    def __post_init__(self) -> None:
        for name, value in (("subject", self.subject),
                            ("relation", self.relation),
                            ("obj", self.obj)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("triple fields must be non-empty")
            if len(value) > MAX_TRIPLE_FIELD_CHARS:
                raise ValueError(
                    f"triple {name} exceeds "
                    f"{MAX_TRIPLE_FIELD_CHARS} characters")
            # Control/bidi/zero-width characters in an identity
            # field are terminal-escape / visual-spoofing /
            # lookalike-entity attacks, never legitimate names.
            if has_dangerous_chars(value) or "\n" in value \
                    or "\t" in value:
                raise ValueError(
                    f"triple {name} contains control or "
                    "bidirectional/zero-width characters")
        if not math.isfinite(self.confidence) \
                or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0.0 and 1.0")


@dataclass(frozen=True)
class Explanation:
    """Candidate paths ending at a target entity.

    This is an inference result over observed triples, not an observed
    fact and not a causal claim.
    """

    target: str
    paths: tuple[tuple[Triple, ...], ...]
    causal_claim: bool = False
    note: str = (
        "Paths show observed relational structure only; scores rank "
        "candidates, they are not reverse probabilities, and no "
        "causation is claimed."
    )


class RelationGraph:
    """Stores observed triples; inferred triples are kept separate."""

    def __init__(self) -> None:
        self._triples: dict[tuple[str, str, str], Triple] = {}
        self._out: dict[str, list[Triple]] = defaultdict(list)
        self._in: dict[str, list[Triple]] = defaultdict(list)
        # Maintained indexes so entities/relations are O(result),
        # not O(graph), on every call (detect_unknown_terms and
        # the Browser state view call them repeatedly).
        self._entities: set[str] = set()
        self._relation_counts: dict[str, int] = defaultdict(int)
        self.observations: list[Triple] = []

    def add(self, triple: Triple) -> None:
        """Add a triple; an observation supersedes an inference."""
        key = (triple.subject, triple.relation, triple.obj)
        existing = self._triples.get(key)
        if existing is None:
            self._triples[key] = triple
            self._out[triple.subject].append(triple)
            self._in[triple.obj].append(triple)
            self._entities.add(triple.subject)
            self._entities.add(triple.obj)
            self._relation_counts[triple.relation] += 1
        elif existing.inferred and not triple.inferred:
            # An actual observation must supersede an earlier inference.
            # Replace the canonical edge in every index so observed-only
            # searches do not accidentally keep treating it as inferred.
            self._triples[key] = triple
            self._out[triple.subject] = [
                triple if item is existing else item
                for item in self._out[triple.subject]
            ]
            self._in[triple.obj] = [
                triple if item is existing else item
                for item in self._in[triple.obj]
            ]
        self.observations.append(triple)

    def add_triple(self, subject: str, relation: str, obj: str,
                   inferred: bool = False,
                   confidence: float = 1.0) -> Triple:
        """Construct and add a triple; returns it."""
        triple = Triple(subject, relation, obj,
                        inferred=inferred,
                        confidence=confidence)
        self.add(triple)
        return triple

    def remove(self, subject: str, relation: str, obj: str) -> bool:
        """Remove a triple from the graph (Stage 7 correction step).

        The observation history is kept: the fact was observed, it is
        just no longer believed.  Returns True if a triple was removed.
        """
        key = (subject, relation, obj)
        triple = self._triples.pop(key, None)
        if triple is None:
            return False
        self._out[subject] = [t for t in self._out[subject]
                              if t is not triple]
        self._in[obj] = [t for t in self._in[obj] if t is not triple]
        self._relation_counts[triple.relation] -= 1
        if self._relation_counts[triple.relation] <= 0:
            del self._relation_counts[triple.relation]
        # An entity leaves the index only when no edge touches it.
        for entity in (subject, obj):
            if not self._out.get(entity) and not self._in.get(entity):
                self._entities.discard(entity)
        return True

    def __len__(self) -> int:
        return len(self._triples)

    def __contains__(self, key: tuple[str, str, str]) -> bool:
        return key in self._triples

    @property
    def entities(self) -> set[str]:
        """All entities touched by at least one stored triple."""
        return set(self._entities)

    @property
    def relations(self) -> set[str]:
        """All relation names present in stored triples."""
        return set(self._relation_counts)

    def stored(self) -> list[Triple]:
        """Current edges, one per key.  The observation log is longer."""
        return list(self._triples.values())

    def outgoing(self, subject: str) -> list[Triple]:
        """Stored triples with this subject (copy, insertion order)."""
        return list(self._out.get(subject, []))

    def objects(self, subject: str, relation: str) -> list[str]:
        """Objects of (subject, relation, .) triples, insertion order."""
        return [t.obj for t in self._out.get(subject, [])
                if t.relation == relation]

    def backward_paths(self, target: str, max_depth: int = 3,
                       max_paths: int = 20,
                       observed_only: bool = True) -> Explanation:
        """Candidate predecessor paths ending at ``target`` (BFS reverse).

        Paths are returned shortest-first.  A path existing does not
        mean its start causes its end.
        """
        if max_depth < 1:
            raise ValueError("max_depth must be >= 1")
        if max_paths < 1:
            raise ValueError("max_paths must be >= 1")
        results: list[tuple[Triple, ...]] = []
        queue: deque[tuple[str, tuple[Triple, ...]]] = deque([(target, ())])
        while queue and len(results) < max_paths:
            node, suffix = queue.popleft()
            if len(suffix) >= max_depth:
                continue
            for triple in self._in.get(node, []):
                if observed_only and triple.inferred:
                    continue
                path = (triple,) + suffix
                results.append(path)
                if triple.subject != target:
                    queue.append((triple.subject, path))
                if len(results) >= max_paths:
                    break
        results.sort(key=lambda p: (len(p), -min(t.confidence for t in p)))
        return Explanation(target=target, paths=tuple(results[:max_paths]))

    def explain_prediction(self, subject: str, relation: str,
                           predicted_obj: str) -> Explanation:
        """Graph paths that could support a readout prediction.

        Looks for paths subject -> ... -> predicted_obj in the observed
        graph.  Support is structural only; ``causal_claim`` stays False.
        """
        explanation = self.backward_paths(predicted_obj, max_depth=3)
        supporting = tuple(
            p for p in explanation.paths if p[0].subject == subject)
        if supporting:
            return Explanation(target=predicted_obj, paths=supporting)
        # No observed path reaches the prediction.  Fall back to the
        # subject's observed context (what the readout actually used),
        # labelled as such -- still structural only, never causal.
        context = tuple((t,) for t in self.outgoing(subject)
                        if not t.inferred)
        return Explanation(
            target=predicted_obj, paths=context,
            note=("No observed path reaches the prediction; showing the "
                  "subject's observed context instead. Structural "
                  "evidence only; no causation is claimed."))
