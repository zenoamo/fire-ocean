"""HARU claim types: the vocabulary of the HARU language layer.

New implementation, started 2026-12-14, guided by the design
contracts in the HARU research handover document.  The layers
that document describes do not exist in this repository and
were not restored; this module is written from scratch.  See
``docs/haru.md`` for the honest status.

Design rules baked into the types:

- Every claim keeps the exact source substring it came from
  (``span``: start/end offsets plus the substring itself) and a
  deterministic ``evidence_id``.  Nothing is paraphrased into
  existence: subject/predicate/object fields, when present, are
  substrings of the source span.
- A claim is never an observed fact.  There is deliberately no
  ``ObservedFact`` type here; language analysis produces claims
  whose epistemic status (asserted / reported / conditional /
  negated / uncertain / unknown) is part of the type, and later
  layers decide what, if anything, to accept.
- Ambiguity is represented, not resolved: unresolved references
  keep their candidate list, ambiguous interpretations keep all
  candidate readings.
- ``confidence`` is cue-string presence (1.0 = the cue substring
  is present in the source), documented as *not* a probability.
  There is no ``epistemic_probability`` field, on purpose.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Optional


def evidence_id_for(source_text: str, start: int, end: int) -> str:
    """Deterministic evidence id for a span of a source text.

    Hash of the full source text plus the span offsets, so the
    same span in the same document always yields the same id,
    and the same words in a different document do not collide
    into shared evidence.
    """
    digest = hashlib.sha256(
        f"{start}:{end}\n{source_text}".encode("utf-8")).hexdigest()
    return f"ev:{digest[:16]}"


@dataclass(frozen=True)
class SourceSpan:
    """An exact substring of the source text, with offsets."""

    start: int
    end: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {"start": self.start, "end": self.end, "text": self.text}


@dataclass(frozen=True)
class Claim:
    """Base class for all HARU language-layer claims.

    ``subject`` is ``None`` when the source omits it; the layer
    never invents a subject.  ``predicate``/``object`` are source
    substrings when a structural split was found, else ``None``
    and the whole span is the content.  ``cues`` lists the cue
    substrings that determined the claim type; ``confidence`` is
    1.0 when those cues are present in the source -- cue
    presence, not a probability that the claim is true.
    """

    span: SourceSpan
    evidence_id: str
    subject: Optional[str] = None
    predicate: Optional[str] = None
    object: Optional[str] = None
    # Content polarity: +1 positive asserted/reported
    # content, -1 negated content (incl. held claims such as
    # reported 開かなかったらしい), 0 for unsigned held
    # content (conditional/uncertain without scoped
    # negation), double negation, and unknowns.
    polarity: int = 1
    modality: str = "asserted"   # asserted|reported|conditional|uncertain|held
    cues: tuple[str, ...] = ()
    time_words: tuple[str, ...] = ()
    confidence: float = 1.0      # cue presence, NOT a probability

    #: Claim-type tag emitted in ``to_dict``; overridden per subclass.
    kind: str = "claim"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "span": self.span.to_dict(),
            "evidence_id": self.evidence_id,
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "polarity": self.polarity,
            "modality": self.modality,
            "cues": list(self.cues),
            "time_words": list(self.time_words),
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class AssertedClaim(Claim):
    """Plainly asserted in the source (still not an observed fact)."""

    kind: str = "asserted"


@dataclass(frozen=True)
class ReportedClaim(Claim):
    """Hearsay / reported speech: someone said so, per the source."""

    kind: str = "reported"
    modality: str = "reported"
    source_hint: Optional[str] = None  # e.g. substring before によると

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["source_hint"] = self.source_hint
        return data


@dataclass(frozen=True)
class ConditionalClaim(Claim):
    """A condition and its retained consequent; not asserted.

    ``polarity`` is -1 when the language layer finds scoped
    negation in the condition or consequent, else 0.
    """

    kind: str = "conditional"
    modality: str = "conditional"
    polarity: int = 0
    condition: Optional[str] = None    # source substring
    consequent: Optional[str] = None   # source substring, retained

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["condition"] = self.condition
        data["consequent"] = self.consequent
        return data


@dataclass(frozen=True)
class NegatedClaim(Claim):
    """Explicitly negated in the source.  Never flipped positive."""

    kind: str = "negated"
    polarity: int = -1


@dataclass(frozen=True)
class UncertainClaim(Claim):
    """Epistemic modality, wishes, questions, double negation: held.

    ``polarity`` is -1 when the language layer finds scoped
    negation in the held content, else 0.
    """

    kind: str = "uncertain"
    modality: str = "uncertain"
    polarity: int = 0
    reason: str = ""  # e.g. "modality", "wish", "question", "double_negation"

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["reason"] = self.reason
        return data


@dataclass(frozen=True)
class Unknown(Claim):
    """Unparseable fragment, retained verbatim with its span."""

    kind: str = "unknown"
    modality: str = "held"
    polarity: int = 0
    reason: str = "unparseable"

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data["reason"] = self.reason
        return data


@dataclass(frozen=True)
class UnresolvedReference:
    """A pronoun/demonstrative whose referent is not decided.

    Kept unresolved even when only one candidate is visible in
    the text: a single candidate is not a resolution.
    """

    span: SourceSpan
    evidence_id: str
    surface: str
    candidates: tuple[str, ...] = ()

    kind: str = "unresolved_reference"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "span": self.span.to_dict(),
            "evidence_id": self.evidence_id,
            "surface": self.surface,
            "candidates": list(self.candidates),
            "resolved": False,
        }


@dataclass(frozen=True)
class AmbiguousInterpretation:
    """Multiple structural readings, all retained, none chosen."""

    span: SourceSpan
    evidence_id: str
    candidates: tuple[str, ...] = ()
    cues: tuple[str, ...] = ()

    kind: str = "ambiguous_interpretation"

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "span": self.span.to_dict(),
            "evidence_id": self.evidence_id,
            "candidates": list(self.candidates),
            "cues": list(self.cues),
        }


@dataclass(frozen=True)
class RelationProposal:
    """A proposed relation between two claim spans.

    Proposals are never executed by the language layer:
    ``status`` is always ``"PROPOSED"`` and ``executed`` always
    ``False``.  ``cause_refused`` records that a causal
    connective was present but causation is explicitly *not*
    claimed.
    """

    relation: str  # temporally_after | under_condition | reports | cause_refused
    source_evidence_id: str
    target_evidence_id: str
    cue: str = ""
    status: str = "PROPOSED"
    executed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "relation": self.relation,
            "source_evidence_id": self.source_evidence_id,
            "target_evidence_id": self.target_evidence_id,
            "cue": self.cue,
            "status": self.status,
            "executed": self.executed,
        }


@dataclass(frozen=True)
class HaruLanguageResult:
    """Output of ``haru_language.analyze``.

    The contract fields are constants of the layer, not findings:
    no rules are discovered, no hypothesis is accepted, and no
    causal claim is made by language analysis alone.
    """

    language_id: str
    source_text: str
    claims: tuple[Claim, ...] = ()
    relation_proposals: tuple[RelationProposal, ...] = ()
    unresolved_references: tuple[UnresolvedReference, ...] = ()
    ambiguous: tuple[AmbiguousInterpretation, ...] = ()
    unknowns: tuple[Unknown, ...] = ()
    discovered_rules: tuple = field(default_factory=tuple)
    hypothesis_accepted: bool = False
    causal_claim: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "language_id": self.language_id,
            "source_text": self.source_text,
            "claims": [c.to_dict() for c in self.claims],
            "relation_proposals": [p.to_dict()
                                    for p in self.relation_proposals],
            "unresolved_references": [r.to_dict()
                                       for r in self.unresolved_references],
            "ambiguous": [a.to_dict() for a in self.ambiguous],
            "unknowns": [u.to_dict() for u in self.unknowns],
            "discovered_rules": list(self.discovered_rules),
            "hypothesis_accepted": self.hypothesis_accepted,
            "causal_claim": self.causal_claim,
        }
