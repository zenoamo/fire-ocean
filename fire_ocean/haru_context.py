"""HARU context layer (layer 3a): integration and contradiction.

New implementation, started 2026-12-14; see ``docs/haru.md``
for the honest status.  Builds on layer 1 (language) and
layer 2 (structure); nothing here is a restoration.

Integration merges entities by *exact name only* -- no synonym
or paraphrase merging -- and keeps every claim with its
evidence id.  The integrated result (entity set, claim
multiset by normalized key, contradiction set) is invariant
under input order; ``to_dict`` sorts so equal integrations
serialize identically regardless of observation order.

Contradiction rule: an asserted claim and a negated claim
with the same subject, normalized content, and object
(本を読んだ vs 新聞を読まなかった do not contradict) contradict when
their explicit time words do not separate them (same time
words, or time unknown on either side).  Different explicit
time words mean no contradiction.  Reported / conditional /
uncertain claims never contradict asserted claims directly;
they are held separately.  A contradiction is recorded as
ambiguous and held -- this layer never resolves which side
is right.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Any, Optional

from .haru_language import analyze
from .haru_structure import (
    HaruStructure,
    claim_object_key,
    effective_time_words,
    normalized_claim_key,
    organize,
    predicate_core,
)
from .haru_types import Claim


@dataclass(frozen=True)
class Contradiction:
    """Opposite-polarity claims, held ambiguous, never resolved."""

    subject: Optional[str]
    content: Optional[str]
    positive_evidence_ids: tuple[str, ...]
    negative_evidence_ids: tuple[str, ...]
    time_words: tuple[str, ...] = ()
    object: Optional[str] = None
    status: str = "AMBIGUOUS_HELD"
    resolved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "content": self.content,
            "object": self.object,
            "positive_evidence_ids": list(self.positive_evidence_ids),
            "negative_evidence_ids": list(self.negative_evidence_ids),
            "time_words": list(self.time_words),
            "status": self.status,
            "resolved": self.resolved,
        }


@dataclass(frozen=True)
class IntegratedClaim:
    """A claim plus its source text and effective time words."""

    claim: Claim
    source_text: str
    time_words: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = self.claim.to_dict()
        data["source_text"] = self.source_text
        data["effective_time_words"] = list(self.time_words)
        return data


@dataclass(frozen=True)
class HaruContext:
    """Order-invariant integration of several observation texts."""

    structures: tuple[HaruStructure, ...]
    integrated_claims: tuple[IntegratedClaim, ...]
    entity_names: tuple[str, ...]
    contradictions: tuple[Contradiction, ...]

    def claim_multiset(self) -> Counter:
        """Normalized-key multiset; order-invariant by construction."""
        return Counter(normalized_claim_key(ic.claim)
                       for ic in self.integrated_claims)

    def held_claims(self) -> tuple[IntegratedClaim, ...]:
        """Reported/conditional/uncertain/unknown: held separately."""
        return tuple(ic for ic in self.integrated_claims
                     if ic.claim.kind not in ("asserted", "negated"))

    def to_dict(self) -> dict[str, Any]:
        claims = sorted(
            (ic.to_dict() for ic in self.integrated_claims),
            key=lambda d: (str(d["subject"]), str(d["predicate"]),
                           d["polarity"], d["evidence_id"]))
        return {
            "entity_names": sorted(self.entity_names),
            "claims": claims,
            "contradictions": [c.to_dict()
                                for c in self.contradictions],
        }


def detect_contradictions(
        integrated: tuple[IntegratedClaim, ...]
) -> tuple[Contradiction, ...]:
    """Same subject+content+object, opposite polarity, unseparated time."""
    positives: dict[tuple, list[IntegratedClaim]] = {}
    negatives: dict[tuple, list[IntegratedClaim]] = {}
    for ic in integrated:
        claim = ic.claim
        if claim.subject is None or predicate_core(claim) is None:
            continue
        key = (claim.subject, predicate_core(claim),
               claim_object_key(claim))
        if claim.kind == "asserted" and claim.polarity > 0:
            positives.setdefault(key, []).append(ic)
        elif claim.kind == "negated" and claim.polarity < 0:
            negatives.setdefault(key, []).append(ic)
        # reported/conditional/uncertain never contradict directly.

    out: list[Contradiction] = []
    for key in sorted(set(positives) & set(negatives),
                      key=lambda k: (str(k[0]), str(k[1]),
                                     str(k[2]))):
        pos, neg = positives[key], negatives[key]
        # Pairwise: a pair is separated only when both sides
        # carry explicit, disjoint time words.  A timeless
        # claim is never separated from anything.
        bad_pos: set[str] = set()
        bad_neg: set[str] = set()
        shared_times: set[str] = set()
        for p in pos:
            for n in neg:
                if p.time_words and n.time_words and \
                        set(p.time_words).isdisjoint(n.time_words):
                    continue
                bad_pos.add(p.claim.evidence_id)
                bad_neg.add(n.claim.evidence_id)
                shared_times |= set(p.time_words) & set(n.time_words)
        if not bad_pos:
            continue
        out.append(Contradiction(
            subject=key[0], content=key[1], object=key[2],
            positive_evidence_ids=tuple(sorted(bad_pos)),
            negative_evidence_ids=tuple(sorted(bad_neg)),
            time_words=tuple(sorted(shared_times)),
        ))
    return tuple(out)


def integrate(texts: list[str]) -> HaruContext:
    """Integrate observation texts; order-invariant result."""
    structures: list[HaruStructure] = []
    integrated: list[IntegratedClaim] = []
    entity_names: list[str] = []
    for text in texts:
        result = analyze(text)
        structure = organize(result)
        structures.append(structure)
        for entity in structure.entities:
            if entity.name not in entity_names:
                entity_names.append(entity.name)
        for claim in result.claims:
            integrated.append(IntegratedClaim(
                claim=claim, source_text=text,
                time_words=effective_time_words(result, claim)))
    integrated_tuple = tuple(integrated)
    return HaruContext(
        structures=tuple(structures),
        integrated_claims=integrated_tuple,
        entity_names=tuple(entity_names),
        contradictions=detect_contradictions(integrated_tuple),
    )
