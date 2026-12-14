"""HARU claim <-> Fire Ocean relation-graph adapter.

New implementation, started 2026-12-14; see
``docs/haru-graph-adapter.md`` for the decision record and
``docs/haru.md`` for the honest status of HARU overall.

The native graph API (``fire_ocean.graph``) is deliberately
small: ``Triple(subject, relation, obj, inferred, confidence)``
stored in a ``RelationGraph``.  It has **no attribute slot** --
no modality, polarity, evidence id, record id, source, or
span.  This adapter therefore keeps an adapter-side
:class:`AnnotatedTriple` as the provenance-carrying record and
converts to the native ``Triple`` only at the lossy boundary
(:meth:`AnnotatedTriple.to_native_triple`).  Anything that
only ever sees the native triple has lost the HARU metadata;
:func:`native_triple_to_claim_dict` says so explicitly instead
of inventing provenance.

Admission rule (the whole point of this module):

- A claim becomes a graph **fact** only when *all* of these
  hold: its kind is ``asserted``, its modality is
  ``"asserted"`` with polarity +1, the observation it came
  from passed the HARU validation gate (decision ``PASS``),
  it has a complete subject/predicate/object split, its
  predicate is not a causal relation name, and the native
  ``Triple`` constructor accepts the fields.  "Graph fact"
  means "admitted asserted claim"; it is not a truth claim
  and not an observed fact -- gate PASS checks contract
  consistency, not truth (see ``haru_gate``).
- Everything else -- reported (hearsay), conditional,
  uncertain (speculation / wish / question / double
  negation), negated, unknown/held, asserted claims from a
  non-PASS observation, incomplete splits, causal
  predicates, native-triple rejections -- becomes an
  **annotated non-fact**: retained with kind, modality,
  polarity, reason, span, evidence/record ids and provenance,
  never silently dropped and never upgraded to a fact.
  Negated claims in particular are never flipped positive
  and never encoded as a positive triple; the native graph
  has no polarity, so they stay annotated-only.
- Relation proposals are never executed here.  A
  ``cause_refused`` proposal is retained as an annotated
  refused proposal; no causal edge is ever created, from a
  proposal or from a causal predicate.
- Duplicate claim ``evidence_id`` values are deduplicated:
  the first occurrence is classified normally, later ones go
  to the ``duplicates`` list as ``duplicate_excluded``
  records carrying their own record id / source, so the
  repeat occurrence is visible but is not re-admitted (and
  does not append a second native observation).  Dedup is
  graph-admission bookkeeping, not an independence judgment:
  identical text from a second declared source shares the
  claim evidence id and is deduplicated here, with its
  provenance preserved in the duplicates list;
  independence accounting stays with ``haru_provenance``.

Gate trust boundary: :func:`adapt_observation` and
:func:`adapt_memory_record` recompute ``analyze`` + the gate
themselves, so a caller cannot forge a PASS for them.
:func:`adapt_claim` / :func:`adapt_claims` take an explicit
``gate_decision`` string for claim-level use; that decision
is caller-asserted and only as trustworthy as the caller --
prefer the observation/record entry points.

Confidence: HARU ``Claim.confidence`` is cue presence, not a
probability, so it is kept adapter-side as ``cue_confidence``
and is *not* copied into native ``Triple.confidence`` (which
keeps the graph default 1.0 for admitted facts).  Conflating
the two would invent a probability HARU refuses to state.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from typing import Any

from .graph import RelationGraph, Triple
from .haru_gate import FAIL, HOLD, PASS, UNVERIFIED, gate_observation
from .haru_language import analyze
from .haru_provenance import Provenance
from .haru_types import Claim, RelationProposal, evidence_id_for

__all__ = [
    "CAUSAL_RELATIONS",
    "AnnotatedProposal",
    "AnnotatedTriple",
    "AdaptationResult",
    "HaruGraphAdapter",
    "adapt_claim",
    "adapt_claims",
    "adapt_memory_record",
    "adapt_observation",
    "native_triple_to_claim_dict",
]

#: Predicate/relation names that would assert causation.
#: A claim carrying one is annotated as refused, never
#: admitted as a graph edge -- even if asserted and gate-PASS.
CAUSAL_RELATIONS = frozenset({
    "cause", "causes", "caused", "caused_by", "cause_of",
    "cause_refused", "causal", "causation",
    "原因", "因果", "引き起こす", "もたらす",
})

_GATE_DECISIONS = (PASS, FAIL, HOLD, UNVERIFIED)

# Per-kind non-fact reasons.  Negated gets its own explicit
# wording: polarity is preserved, never flipped.
_KIND_REASONS = {
    "reported": "reported_hearsay_not_asserted",
    "conditional": "conditional_not_asserted",
    "uncertain": "uncertain_held_not_asserted",
    "negated": "negated_polarity_-1_never_flipped_to_positive",
    "unknown": "unknown_held_not_asserted",
}


@dataclass(frozen=True)
class AnnotatedTriple:
    """One HARU claim, classified for graph admission.

    ``status`` is ``"fact"`` (admitted; convertible to a
    native ``Triple``), ``"annotated_non_fact"`` (retained,
    not a graph fact), or ``"duplicate_excluded"`` (repeat
    ``evidence_id``; retained, not re-admitted).  ``reason``
    is a stable machine-readable string explaining the
    classification.  Provenance fields: ``evidence_id`` is
    the claim-span id, ``record_evidence_id`` the whole-text
    id when known, ``record_id`` which stored record it came
    from (``None`` when the caller did not supply one -- never
    invented), ``source_id``/``derived_from``/``origin_note``
    from ``haru_provenance.Provenance``, and ``source_hint``
    the in-text hearsay attribution (e.g. substring before
    によると), which is a different thing from ``source_id``.
    """

    status: str  # fact | annotated_non_fact | duplicate_excluded
    reason: str
    kind: str
    modality: str
    polarity: int
    subject: str | None
    predicate: str | None
    object: str | None
    evidence_id: str
    gate_decision: str
    record_id: str | None = None
    record_evidence_id: str | None = None
    source_id: str | None = None
    derived_from: tuple[str, ...] = ()
    origin_note: str | None = None
    source_hint: str | None = None
    condition: str | None = None
    consequent: str | None = None
    claim_reason: str | None = None  # uncertain/unknown reason
    span_start: int | None = None
    span_end: int | None = None
    span_text: str | None = None
    cues: tuple[str, ...] = ()
    time_words: tuple[str, ...] = ()
    cue_confidence: float = 1.0  # cue presence, NOT a probability
    causal_claim: bool = False

    @property
    def is_fact(self) -> bool:
        return self.status == "fact"

    def to_native_triple(self) -> Triple | None:
        """Native graph triple, or ``None`` for non-facts.

        This is the lossy boundary: the native ``Triple``
        carries only subject/relation/obj (plus graph-side
        ``inferred=False`` and default confidence).  Modality,
        polarity, evidence/record ids, source, span, cues and
        gate decision stay adapter-side on this object.
        """
        if not self.is_fact:
            return None
        if self.subject is None or self.predicate is None \
                or self.object is None:
            # Only reachable for a manually constructed fact:
            # classification never marks an incomplete claim a
            # fact. Keep the native constructor's failure type
            # instead of inventing a field or silently dropping.
            raise ValueError("triple fields must be non-empty")
        # Fact classification already verified completeness
        # and native-constructor acceptance.
        return Triple(self.subject, self.predicate, self.object,
                      inferred=False, confidence=1.0)

    def to_claim_dict(self) -> dict[str, Any]:
        """HARU claim-like dict with provenance preserved."""
        return {
            "kind": self.kind,
            "modality": self.modality,
            "polarity": self.polarity,
            "subject": self.subject,
            "predicate": self.predicate,
            "object": self.object,
            "evidence_id": self.evidence_id,
            "record_id": self.record_id,
            "record_evidence_id": self.record_evidence_id,
            "provenance": {
                "source_id": self.source_id,
                "derived_from": list(self.derived_from),
                "origin_note": self.origin_note,
            },
            "source_hint": self.source_hint,
            "condition": self.condition,
            "consequent": self.consequent,
            "claim_reason": self.claim_reason,
            "span": {"start": self.span_start,
                     "end": self.span_end,
                     "text": self.span_text},
            "cues": list(self.cues),
            "time_words": list(self.time_words),
            "cue_confidence": self.cue_confidence,
            "gate_decision": self.gate_decision,
            "graph_status": self.status,
            "graph_reason": self.reason,
            "is_fact": self.is_fact,
            "causal_claim": False,
            "provenance_status": "preserved_adapter_side",
        }

    def to_dict(self) -> dict[str, Any]:
        return self.to_claim_dict()


@dataclass(frozen=True)
class AnnotatedProposal:
    """A relation proposal, retained but never executed.

    ``cause_refused`` proposals are annotated as refused;
    other proposals (``temporally_after`` / ``under_condition``
    / ``reports``) are annotated as not executed by this
    adapter.  No proposal of any kind becomes a graph edge
    here, so no causal edge can originate from one.
    """

    relation: str
    source_evidence_id: str
    target_evidence_id: str
    cue: str
    gate_decision: str
    reason: str
    record_id: str | None = None
    source_id: str | None = None
    status: str = "PROPOSED"
    executed: bool = False
    causal_claim: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "relation": self.relation,
            "source_evidence_id": self.source_evidence_id,
            "target_evidence_id": self.target_evidence_id,
            "cue": self.cue,
            "gate_decision": self.gate_decision,
            "reason": self.reason,
            "record_id": self.record_id,
            "source_id": self.source_id,
            "status": self.status,
            "executed": self.executed,
            "causal_claim": False,
        }


@dataclass(frozen=True)
class AdaptationResult:
    """Classification of every claim in one observation/batch.

    Accounting invariant: ``len(facts) + len(annotated) +
    len(duplicates)`` equals the number of input claims --
    nothing is silently dropped.  Proposals and held items
    (unknown / ambiguous / unresolved-reference evidence ids,
    when adapting a whole observation) are reported
    separately and never become edges.
    """

    facts: tuple[AnnotatedTriple, ...] = ()
    annotated: tuple[AnnotatedTriple, ...] = ()
    duplicates: tuple[AnnotatedTriple, ...] = ()
    proposals: tuple[AnnotatedProposal, ...] = ()
    gate_decision: str = UNVERIFIED
    record_id: str | None = None
    record_evidence_id: str | None = None
    source_id: str | None = None
    unknown_evidence_ids: tuple[str, ...] = ()
    ambiguous_evidence_ids: tuple[str, ...] = ()
    unresolved_reference_evidence_ids: tuple[str, ...] = ()

    @property
    def accounted_claims(self) -> int:
        return (len(self.facts) + len(self.annotated)
                + len(self.duplicates))

    def add_facts_to(self, graph: RelationGraph) -> int:
        """Add only the facts' native triples; returns count.

        Annotated non-facts, duplicates and proposals are
        never added -- there is no path from them to an edge.
        """
        added = 0
        for fact in self.facts:
            triple = fact.to_native_triple()
            if triple is not None:
                graph.add(triple)
                added += 1
        return added

    def to_dict(self) -> dict[str, Any]:
        return {
            "facts": [f.to_dict() for f in self.facts],
            "annotated": [a.to_dict() for a in self.annotated],
            "duplicates": [d.to_dict() for d in self.duplicates],
            "proposals": [p.to_dict() for p in self.proposals],
            "gate_decision": self.gate_decision,
            "record_id": self.record_id,
            "record_evidence_id": self.record_evidence_id,
            "source_id": self.source_id,
            "unknown_evidence_ids": list(
                self.unknown_evidence_ids),
            "ambiguous_evidence_ids": list(
                self.ambiguous_evidence_ids),
            "unresolved_reference_evidence_ids": list(
                self.unresolved_reference_evidence_ids),
            "accounted_claims": self.accounted_claims,
        }


def _check_gate_decision(gate_decision: str) -> str:
    if gate_decision not in _GATE_DECISIONS:
        raise ValueError(
            f"gate_decision must be one of {_GATE_DECISIONS}, "
            f"not {gate_decision!r}")
    return gate_decision


def _check_provenance(
        provenance: Provenance | None) -> Provenance:
    if provenance is None:
        return Provenance()
    if not isinstance(provenance, Provenance):
        raise ValueError(
            "provenance must be a Provenance instance or None")
    return provenance


def adapt_claim(
        claim: Claim,
        *,
        gate_decision: str,
        provenance: Provenance | None = None,
        record_id: str | None = None,
        record_evidence_id: str | None = None,
) -> AnnotatedTriple:
    """Classify one claim.  ``gate_decision`` is caller-asserted.

    Prefer :func:`adapt_observation` /
    :func:`adapt_memory_record`, which recompute the gate;
    this entry point exists for claim-level batches whose
    gate decision the caller already holds.
    """
    _check_gate_decision(gate_decision)
    prov = _check_provenance(provenance)
    span = getattr(claim, "span", None)
    base = AnnotatedTriple(
        status="annotated_non_fact",
        reason="unclassified",
        kind=claim.kind,
        modality=claim.modality,
        polarity=claim.polarity,
        subject=claim.subject,
        predicate=claim.predicate,
        object=claim.object,
        evidence_id=claim.evidence_id,
        gate_decision=gate_decision,
        record_id=record_id,
        record_evidence_id=record_evidence_id,
        source_id=prov.source_id,
        derived_from=tuple(prov.derived_from),
        origin_note=prov.origin_note,
        source_hint=getattr(claim, "source_hint", None),
        condition=getattr(claim, "condition", None),
        consequent=getattr(claim, "consequent", None),
        claim_reason=getattr(claim, "reason", None) or None,
        span_start=getattr(span, "start", None),
        span_end=getattr(span, "end", None),
        span_text=getattr(span, "text", None),
        cues=tuple(claim.cues),
        time_words=tuple(claim.time_words),
        cue_confidence=claim.confidence,
    )

    def annotated(reason: str) -> AnnotatedTriple:
        return replace(base, reason=reason)

    # Kind first: reported/conditional/uncertain/negated/
    # unknown are non-facts regardless of gate decision --
    # a conditional from a PASS observation is still not
    # asserted, and a negated claim is never flipped.
    if claim.kind != "asserted":
        return annotated(_KIND_REASONS.get(
            claim.kind, f"kind_{claim.kind}_not_asserted"))
    if claim.modality != "asserted" or claim.polarity != 1:
        return annotated(
            "asserted_kind_with_inconsistent_modality_or_polarity")
    if gate_decision != PASS:
        return annotated(
            f"asserted_but_gate_{gate_decision.lower()}_not_pass")
    if claim.predicate is not None \
            and claim.predicate.strip().lower() in CAUSAL_RELATIONS:
        return annotated("causal_relation_refused_never_an_edge")
    subject, predicate, obj = claim.subject, claim.predicate, claim.object
    missing = [name for name, value in (
        ("subject", subject),
        ("predicate", predicate),
        ("object", obj)) if not value]
    if missing or subject is None or predicate is None or obj is None:
        # The native graph requires all three fields; the
        # adapter never invents the missing one.
        return annotated(
            "incomplete_triple_missing_" + "_".join(missing))
    try:
        Triple(subject, predicate, obj,
               inferred=False, confidence=1.0)
    except ValueError as exc:
        # e.g. control/bidi characters or overlong fields:
        # retained annotated, never raised away or dropped.
        return annotated(f"native_triple_rejected: {exc}")
    return replace(base, status="fact",
                   reason="asserted_claim_from_gate_pass_observation")


def _annotate_proposal(
        proposal: RelationProposal,
        *,
        gate_decision: str,
        record_id: str | None,
        source_id: str | None,
) -> AnnotatedProposal:
    if proposal.relation == "cause_refused":
        reason = ("cause_refused_proposal_retained_never_"
                  "a_causal_edge")
    else:
        reason = "relation_proposal_not_executed_by_adapter"
    return AnnotatedProposal(
        relation=proposal.relation,
        source_evidence_id=proposal.source_evidence_id,
        target_evidence_id=proposal.target_evidence_id,
        cue=proposal.cue,
        gate_decision=gate_decision,
        reason=reason,
        record_id=record_id,
        source_id=source_id,
        status=proposal.status,
        executed=False,
    )


def adapt_claims(
        claims: Iterable[Claim],
        *,
        gate_decision: str,
        proposals: Iterable[RelationProposal] = (),
        provenance: Provenance | None = None,
        record_id: str | None = None,
        record_evidence_id: str | None = None,
        seen_evidence_ids: set[str] | None = None,
        force_non_fact_reason: str | None = None,
) -> AdaptationResult:
    """Classify a claim batch, deduplicating by evidence id.

    ``seen_evidence_ids``, when supplied, is the caller's
    dedup registry across batches and is updated in place
    with newly seen claim evidence ids (the stateful
    :class:`HaruGraphAdapter` uses it); without it, dedup
    applies within this batch only.
    ``force_non_fact_reason`` downgrades would-be facts to
    annotated non-facts with that reason (e.g. a duplicate
    memory record); it never upgrades anything.
    """
    _check_gate_decision(gate_decision)
    prov = _check_provenance(provenance)
    seen: set[str] = seen_evidence_ids \
        if seen_evidence_ids is not None else set()
    facts: list[AnnotatedTriple] = []
    annotated: list[AnnotatedTriple] = []
    duplicates: list[AnnotatedTriple] = []
    for claim in claims:
        item = adapt_claim(
            claim, gate_decision=gate_decision, provenance=prov,
            record_id=record_id,
            record_evidence_id=record_evidence_id)
        if claim.evidence_id in seen:
            duplicates.append(replace(
                item, status="duplicate_excluded",
                reason="duplicate_evidence_id_already_adapted"))
            continue
        seen.add(claim.evidence_id)
        if item.is_fact and force_non_fact_reason:
            item = replace(item, status="annotated_non_fact",
                           reason=force_non_fact_reason)
        (facts if item.is_fact else annotated).append(item)
    return AdaptationResult(
        facts=tuple(facts),
        annotated=tuple(annotated),
        duplicates=tuple(duplicates),
        proposals=tuple(
            _annotate_proposal(
                p, gate_decision=gate_decision,
                record_id=record_id, source_id=prov.source_id)
            for p in proposals),
        gate_decision=gate_decision,
        record_id=record_id,
        record_evidence_id=record_evidence_id,
        source_id=prov.source_id,
    )


def adapt_observation(
        text: str,
        *,
        provenance: Provenance | None = None,
        record_id: str | None = None,
        seen_evidence_ids: set[str] | None = None,
) -> AdaptationResult:
    """Analyze + gate ``text`` here, then classify its claims.

    The gate is recomputed inside the adapter, so only
    asserted claims from a genuinely gate-PASS observation
    can become facts through this path.  Held material
    (unknown / ambiguous / unresolved references) is reported
    by evidence id in the result, not dropped.
    """
    if not isinstance(text, str):
        raise ValueError("observation text must be a string")
    prov = _check_provenance(provenance)
    result = analyze(text)
    report = gate_observation(text, result=result,
                              provenance=prov)
    adapted = adapt_claims(
        result.claims,
        gate_decision=report.decision,
        proposals=result.relation_proposals,
        provenance=prov,
        record_id=record_id,
        record_evidence_id=evidence_id_for(text, 0, len(text)),
        seen_evidence_ids=seen_evidence_ids,
    )
    return replace(
        adapted,
        unknown_evidence_ids=tuple(
            u.evidence_id for u in result.unknowns),
        ambiguous_evidence_ids=tuple(
            a.evidence_id for a in result.ambiguous),
        unresolved_reference_evidence_ids=tuple(
            r.evidence_id for r in result.unresolved_references),
    )


def adapt_memory_record(
        record: Any,
        *,
        seen_evidence_ids: set[str] | None = None,
) -> AdaptationResult:
    """Classify a ``haru_memory.MemoryRecord`` (duck-typed).

    The record's source text is re-analyzed and re-gated
    here rather than trusting that admission happened, and
    the record's own ``record_id`` / whole-text
    ``evidence_id`` / provenance are carried through.  A
    record flagged ``duplicate_of`` never yields facts (its
    claims become annotated non-facts): a duplicate record
    is not independent evidence.  Whether a record has been
    *superseded* by a later correction is not visible from
    the record alone -- feed live records; that limit is
    documented in ``docs/haru-graph-adapter.md``.
    """
    prov = _check_provenance(
        getattr(record, "provenance", None))
    text = record.source_text
    result = analyze(text)
    report = gate_observation(text, result=result,
                              provenance=prov)
    force = ("duplicate_memory_record_not_independent_evidence"
             if getattr(record, "duplicate_of", None)
             else None)
    adapted = adapt_claims(
        result.claims,
        gate_decision=report.decision,
        proposals=result.relation_proposals,
        provenance=prov,
        record_id=record.record_id,
        record_evidence_id=record.evidence_id,
        seen_evidence_ids=seen_evidence_ids,
        force_non_fact_reason=force,
    )
    return replace(
        adapted,
        unknown_evidence_ids=tuple(
            u.evidence_id for u in result.unknowns),
        ambiguous_evidence_ids=tuple(
            a.evidence_id for a in result.ambiguous),
        unresolved_reference_evidence_ids=tuple(
            r.evidence_id for r in result.unresolved_references),
    )


def native_triple_to_claim_dict(
        triple: Triple,
        annotated: AnnotatedTriple | None = None,
) -> dict[str, Any]:
    """Reverse direction: native triple -> claim-like dict.

    With the adapter-side ``annotated`` record supplied (or
    looked up via :class:`HaruGraphAdapter`), provenance is
    preserved exactly.  A bare native triple has already lost
    modality/polarity/evidence/source at the lossy boundary:
    those fields are ``None`` and ``provenance_status`` says
    ``"unavailable_lossy_native"`` -- provenance is never
    invented, and a bare triple is not re-labelled asserted
    HARU content.
    """
    if annotated is not None:
        if (annotated.subject, annotated.predicate,
                annotated.object) != (triple.subject,
                                      triple.relation,
                                      triple.obj):
            raise ValueError(
                "annotated record does not match native triple")
        data = annotated.to_claim_dict()
        data["inferred"] = triple.inferred
        data["native_confidence"] = triple.confidence
        return data
    return {
        "kind": None,
        "modality": None,
        "polarity": None,
        "subject": triple.subject,
        "predicate": triple.relation,
        "object": triple.obj,
        "evidence_id": None,
        "record_id": None,
        "record_evidence_id": None,
        "provenance": {"source_id": None, "derived_from": [],
                       "origin_note": None},
        "source_hint": None,
        "gate_decision": None,
        "graph_status": "native_triple_only",
        "is_fact": None,
        "inferred": triple.inferred,
        "native_confidence": triple.confidence,
        "causal_claim": False,
        "provenance_status": "unavailable_lossy_native",
    }


class HaruGraphAdapter:
    """Stateful adapter owning a graph + annotated records.

    Ingesting adds only fact triples to ``graph``; annotated
    non-facts, duplicates and refused/other proposals
    accumulate adapter-side.  Claim evidence ids are
    deduplicated across ingests.  The same subject/predicate/
    object asserted by *different* evidence yields multiple
    annotated facts (each with its own provenance) over one
    native graph edge; :meth:`claim_dicts_for` returns all
    of them, :meth:`claim_dict_for` the first recorded.
    """

    def __init__(self,
                 graph: RelationGraph | None = None) -> None:
        self.graph = graph if graph is not None \
            else RelationGraph()
        self._seen_evidence_ids: set[str] = set()
        self._facts: list[AnnotatedTriple] = []
        self._annotated: list[AnnotatedTriple] = []
        self._duplicates: list[AnnotatedTriple] = []
        self._proposals: list[AnnotatedProposal] = []

    @property
    def facts(self) -> tuple[AnnotatedTriple, ...]:
        return tuple(self._facts)

    @property
    def annotated(self) -> tuple[AnnotatedTriple, ...]:
        return tuple(self._annotated)

    @property
    def duplicates(self) -> tuple[AnnotatedTriple, ...]:
        return tuple(self._duplicates)

    @property
    def proposals(self) -> tuple[AnnotatedProposal, ...]:
        return tuple(self._proposals)

    def _ingest(self, result: AdaptationResult) -> AdaptationResult:
        result.add_facts_to(self.graph)
        self._facts.extend(result.facts)
        self._annotated.extend(result.annotated)
        self._duplicates.extend(result.duplicates)
        self._proposals.extend(result.proposals)
        return result

    def ingest_observation(
            self,
            text: str,
            *,
            provenance: Provenance | None = None,
            record_id: str | None = None,
    ) -> AdaptationResult:
        return self._ingest(adapt_observation(
            text, provenance=provenance, record_id=record_id,
            seen_evidence_ids=self._seen_evidence_ids))

    def ingest_record(self, record: Any) -> AdaptationResult:
        return self._ingest(adapt_memory_record(
            record, seen_evidence_ids=self._seen_evidence_ids))

    def ingest_claims(
            self,
            claims: Iterable[Claim],
            *,
            gate_decision: str,
            proposals: Iterable[RelationProposal] = (),
            provenance: Provenance | None = None,
            record_id: str | None = None,
            record_evidence_id: str | None = None,
    ) -> AdaptationResult:
        """Claim-level ingest; gate decision is caller-asserted."""
        return self._ingest(adapt_claims(
            claims, gate_decision=gate_decision,
            proposals=proposals, provenance=provenance,
            record_id=record_id,
            record_evidence_id=record_evidence_id,
            seen_evidence_ids=self._seen_evidence_ids))

    def claim_dicts_for(
            self, triple: Triple) -> tuple[dict[str, Any], ...]:
        """All provenance records behind a native triple."""
        return tuple(
            fact.to_claim_dict() for fact in self._facts
            if (fact.subject, fact.predicate, fact.object)
            == (triple.subject, triple.relation, triple.obj))

    def claim_dict_for(self, triple: Triple) -> dict[str, Any]:
        """First provenance record for a native triple.

        Falls back to the explicit lossy-native dict when the
        adapter has no record for the triple (e.g. it was
        added to the graph outside the adapter).
        """
        dicts = self.claim_dicts_for(triple)
        if dicts:
            data = dict(dicts[0])
            data["inferred"] = triple.inferred
            data["native_confidence"] = triple.confidence
            data["provenance_record_count"] = len(dicts)
            return data
        return native_triple_to_claim_dict(triple)
