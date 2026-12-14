"""HARU structure layer (layer 2): organization, not resolution.

New implementation, started 2026-12-14, guided by the design
contracts in the HARU research handover document.  The layers
that document describes do not exist in this repository and
were not restored; this module is written from scratch on top
of the layer-1 language analysis.  See ``docs/haru.md``.

What this layer does:

- Groups layer-1 claims by kind.
- Collects explicit entities (subjects/objects that appear as
  source substrings) with their spans and evidence ids.
- Enriches unresolved references with candidate entities seen
  earlier in the text.  Candidates are *never* a resolution:
  ``resolved`` stays ``False`` even with exactly one candidate.
- Carries relation proposals through unchanged (still
  ``PROPOSED`` / ``executed=False``).
- Builds an ambiguity registry: ambiguous interpretations,
  unresolved references, and unknowns, all held.
- Detects duplicate claims (same normalized subject / content /
  object / polarity / kind).  A held claim never duplicates an
  asserted one, and different objects never duplicate each
  other.  All evidence ids are retained, but duplicates are
  explicitly *not* independent evidence.

Normalization is a documented heuristic, not semantics: the
predicate core strips negation/modality/inflection suffixes so
``開いた`` and ``開かなかった`` share a core, and nominal
predicates key on their object (``猫は動物だ`` /
``猫は動物ではない``).  No synonym or paraphrase merging is
done; different words are different keys.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

from .haru_language import LEXICAL_NAI_STEMS
from .haru_types import (
    Claim,
    HaruLanguageResult,
    RelationProposal,
    SourceSpan,
    UnresolvedReference,
)

# Suffixes stripped (longest first, repeatedly) to get a
# predicate core shared by positive/negative/inflected forms.
_CORE_SUFFIXES = (
    "かもしれません", "かもしれない", "ではありませんでした",
    "ではありません", "ではない", "じゃなかった", "じゃない",
    "くなかった", "なかった", "ないわけではない", "なくはない",
    "ませんでした", "ません", "でした", "である", "だった",
    "かった", "くない", "らしい", "そうだ", "そうです",
    "だろう", "でしょう", "はずだ", "はずです", "と思う",
    "たいです", "たい", "っぽい", "かも", "って", "ます", "です",
    "ない", "だ", "た", "て", "る", "う", "い", "か", "ら",
    "っ", "く", "に", "よ", "ね", "な",
    # Verb stem-final kana left by past/negative stripping:
    # 読んだ/読まなかった -> 読, 飛んだ/飛ばなかった -> 飛,
    # 泳いだ/泳がなかった -> 泳, 話した/話さなかった -> 話.
    "ん", "ま", "ば", "が", "さ", "わ",
)
_NOMINAL_PREDICATES = ("である", "でした", "です", "だった", "だ")
_KANJI = re.compile(r"[一-鿿]")


def predicate_core(claim: Claim) -> Optional[str]:
    """Normalized content key for a claim, or ``None``.

    Nominal predicates key on the object substring; verbal
    predicates key on the suffix-stripped stem.  This is a
    surface heuristic: ``開いた``/``開かなかった`` share the
    core ``開``; ``開けた`` keys on ``開け`` (a different
    stem, not merged).  Lexical-ない adjectives key on their
    stem, so ``危ない``/``危なくない``/``危なかった`` share
    the core ``危な``.  Documented limit: unrelated words
    sharing a stripped stem still collide.
    """
    predicate = claim.predicate
    if predicate is None:
        return None
    if predicate in _NOMINAL_PREDICATES and claim.object:
        return claim.object
    core = predicate
    # Leading time words are when, not what: 昨日開いた and
    # 開かなかった share the content core 開 (time separation
    # is handled by effective_time_words, not the core).
    for word in sorted(claim.time_words, key=len, reverse=True):
        if core.startswith(word) and len(core) > len(word):
            core = core[len(word):]
    # 猫は動物ではない: predicate carries the nominal object.
    for suffix in ("ではありません", "ではない", "じゃなかった",
                   "じゃない"):
        if core.endswith(suffix) and len(core) > len(suffix):
            return core[:-len(suffix)]
    # Lexical ない: 危ない keys on the stem 危な, matching
    # 危なくない (strip くない) and 危なかった (strip かった).
    for word, stem in LEXICAL_NAI_STEMS.items():
        if core == word or core == word + "です":
            core = stem
            break
    changed = True
    while changed:
        changed = False
        for suffix in _CORE_SUFFIXES:
            if core.endswith(suffix) and len(core) > len(suffix):
                core = core[:-len(suffix)]
                changed = True
                break
    return core or None


_NOMINAL_NEGATION_SUFFIXES = ("ではありません", "ではない",
                              "じゃなかった", "じゃない")


def claim_object_key(claim: Claim) -> Optional[str]:
    """Object component of the matching key, or ``None``.

    Nominal predicates (猫は動物だ) already key their content
    on the object substring, and their negation (猫は動物では
    ない) carries no object field; returning ``None`` for both
    keeps them matching.  For verbal predicates the object is
    part of the claim identity: 本を読んだ and 新聞を読んだ
    are different claims.  ``None`` handling is strict, never
    a wildcard: an unspecified object matches only an
    unspecified object.
    """
    if claim.predicate in _NOMINAL_PREDICATES:
        return None
    if claim.predicate and claim.predicate.endswith(
            _NOMINAL_NEGATION_SUFFIXES):
        return None
    return claim.object


def normalized_claim_key(claim: Claim) -> tuple:
    """(subject, content, object, polarity, kind) key.

    Used for duplicate grouping and claim-multiset identity.
    ``kind`` is included so a held claim (reported /
    conditional / uncertain) never duplicates an asserted or
    negated one, even at the same polarity.
    """
    return (claim.subject, predicate_core(claim),
            claim_object_key(claim), claim.polarity, claim.kind)


def effective_time_words(result: HaruLanguageResult,
                         claim: Claim) -> tuple[str, ...]:
    """Time words for a claim, incl. a preceding time-only clause.

    Layer 1 splits ``昨日、扉は開いた`` into a time-only unknown
    clause plus the main claim; the time word belongs to the
    following claim for contradiction purposes.
    """
    if claim.time_words:
        return claim.time_words
    previous: Optional[Claim] = None
    for other in result.claims:
        if other is claim:
            break
        previous = other
    if previous is not None and previous.kind == "unknown" \
            and previous.time_words \
            and previous.span.end <= claim.span.start:
        return previous.time_words
    return ()


@dataclass(frozen=True)
class Entity:
    """An explicit subject/object substring, with provenance."""

    name: str
    roles: tuple[str, ...]          # "subject" / "object"
    spans: tuple[SourceSpan, ...]
    evidence_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "roles": list(self.roles),
            "spans": [s.to_dict() for s in self.spans],
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class DuplicateGroup:
    """Claims with the same normalized key.

    All evidence ids are retained; ``independent_count`` is 1
    by construction -- duplicates are not independent evidence.
    """

    subject: Optional[str]
    content: Optional[str]
    polarity: int
    evidence_ids: tuple[str, ...]
    independent_count: int = 1
    object: Optional[str] = None
    kind: str = "asserted"

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "content": self.content,
            "object": self.object,
            "polarity": self.polarity,
            "kind": self.kind,
            "evidence_ids": list(self.evidence_ids),
            "count": len(self.evidence_ids),
            "independent_count": self.independent_count,
        }


@dataclass(frozen=True)
class AmbiguityEntry:
    """One held ambiguity: never resolved by this layer."""

    kind: str  # ambiguous_interpretation|unresolved_reference|unknown
    evidence_id: str
    surface: str
    candidates: tuple[str, ...] = ()
    resolved: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "evidence_id": self.evidence_id,
            "surface": self.surface,
            "candidates": list(self.candidates),
            "resolved": self.resolved,
        }


@dataclass(frozen=True)
class HaruStructure:
    """Layer-2 organization of one layer-1 result."""

    source_text: str
    claims: tuple[Claim, ...]
    claims_by_kind: dict[str, tuple[Claim, ...]]
    entities: tuple[Entity, ...]
    references: tuple[UnresolvedReference, ...]
    relations: tuple[RelationProposal, ...]
    ambiguity_registry: tuple[AmbiguityEntry, ...]
    duplicate_groups: tuple[DuplicateGroup, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_text": self.source_text,
            "claims_by_kind": {
                kind: [c.to_dict() for c in claims]
                for kind, claims in sorted(self.claims_by_kind.items())
            },
            "entities": [e.to_dict() for e in self.entities],
            "references": [r.to_dict() for r in self.references],
            "relations": [r.to_dict() for r in self.relations],
            "ambiguity_registry": [a.to_dict()
                                    for a in self.ambiguity_registry],
            "duplicate_groups": [d.to_dict()
                                  for d in self.duplicate_groups],
        }


def organize(result: HaruLanguageResult) -> HaruStructure:
    """Organize a layer-1 result; deterministic, evidence kept."""
    by_kind: dict[str, list[Claim]] = {}
    for claim in result.claims:
        by_kind.setdefault(claim.kind, []).append(claim)

    # Explicit entities in first-appearance order.
    entity_data: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    def add_entity(name: Optional[str], role: str, claim: Claim) -> None:
        if not name:
            return
        if name not in entity_data:
            entity_data[name] = {"roles": [], "spans": [],
                                 "evidence_ids": [],
                                 "first_start": claim.span.start}
            order.append(name)
        data = entity_data[name]
        if role not in data["roles"]:
            data["roles"].append(role)
        if claim.span not in data["spans"]:
            data["spans"].append(claim.span)
        if claim.evidence_id not in data["evidence_ids"]:
            data["evidence_ids"].append(claim.evidence_id)

    for claim in result.claims:
        # Only asserted/negated claims contribute entities;
        # held claims (hearsay etc.) have unreliable splits.
        if claim.kind not in ("asserted", "negated"):
            continue
        add_entity(claim.subject, "subject", claim)
        add_entity(claim.object, "object", claim)
    entities = tuple(
        Entity(name=name,
               roles=tuple(entity_data[name]["roles"]),
               spans=tuple(entity_data[name]["spans"]),
               evidence_ids=tuple(entity_data[name]["evidence_ids"]))
        for name in order)

    # Reference candidates: explicit entities whose first
    # appearance precedes the reference.  Never resolved.
    references: list[UnresolvedReference] = []
    for ref in result.unresolved_references:
        candidates = tuple(
            name for name in order
            if entity_data[name]["first_start"] < ref.span.start
            and name != ref.surface)
        merged = tuple(dict.fromkeys((*ref.candidates, *candidates)))
        references.append(UnresolvedReference(
            span=ref.span, evidence_id=ref.evidence_id,
            surface=ref.surface, candidates=merged))

    registry: list[AmbiguityEntry] = []
    for amb in result.ambiguous:
        registry.append(AmbiguityEntry(
            kind="ambiguous_interpretation",
            evidence_id=amb.evidence_id, surface=amb.span.text,
            candidates=amb.candidates))
    for ref in references:
        registry.append(AmbiguityEntry(
            kind="unresolved_reference",
            evidence_id=ref.evidence_id, surface=ref.surface,
            candidates=ref.candidates))
    for unknown in result.unknowns:
        registry.append(AmbiguityEntry(
            kind="unknown", evidence_id=unknown.evidence_id,
            surface=unknown.span.text))

    groups: dict[tuple, list[str]] = {}
    for claim in result.claims:
        if claim.subject is None or predicate_core(claim) is None:
            continue
        key = normalized_claim_key(claim)
        groups.setdefault(key, []).append(claim.evidence_id)
    duplicates = tuple(
        DuplicateGroup(subject=key[0], content=key[1],
                       object=key[2], polarity=key[3], kind=key[4],
                       evidence_ids=tuple(ids))
        for key, ids in groups.items() if len(ids) > 1)

    return HaruStructure(
        source_text=result.source_text,
        claims=result.claims,
        claims_by_kind={k: tuple(v) for k, v in by_kind.items()},
        entities=entities,
        references=tuple(references),
        relations=result.relation_proposals,
        ambiguity_registry=tuple(registry),
        duplicate_groups=duplicates,
    )
