"""HARU stage 5: backward reasoning (conclusion -> premises).

New implementation, started 2026-12-14; see ``docs/haru.md``
for the honest status.  Builds on ``haru_reason.verify``;
nothing here is a restoration.

``explain(conclusion, observations)`` works backwards: it
states what premises a conclusion would require, searches
the observations for supporting *and* counter evidence, and
reports what is still missing.  It invents no premise and
no evidence: matching, polarity, time, held-claim and
independence rules are exactly ``verify``'s, because the
verdict underneath is ``verify``'s.

Rules, enforced and tested:

- Single-claim scope, consistent with ``verify``.  A
  multi-claim conclusion is ``OUT_OF_MODEL`` with every
  claim listed in ``unresolved_dependencies``; extra claims
  are never silently dropped, and each part must be
  explained separately.  A held (reported / conditional /
  uncertain) conclusion is likewise out of model, and a
  conclusion with no identified subject is ``UNIDENTIFIED``
  -- the subject is never invented.
- Causal conclusions are ``OUT_OF_MODEL``.  Temporal order
  and co-occurrence are never causal, and this layer has no
  causal model to reason backwards with.  ``causal_claim``
  is always ``False``.
- Counterevidence is searched for, not waited for: every
  explanation reports it, and its presence makes the result
  ``CONTESTED`` (support and counter both present) or
  ``CONTRADICTED`` (counter only).  Contradictions are held
  ambiguous; they are never resolved by counting roots or
  by vote.
- Independence is verified dependency roots.  The same
  source twice, or a republication derived from it, is one
  root and is never double-counted; unspecified provenance
  is unverified and counts zero toward support.
- Held observations (hearsay / conditional / speculation /
  time-mismatched) are listed, never upgraded: held-only
  matching evidence is ``INSUFFICIENT``, with the missing
  direct observation named.
- Abstention is the default under uncertainty.  The result
  is ``SUPPORTED`` only when ``verify`` accepts: matching
  direct evidence, no counterevidence, at least two
  verified independent roots, no unverified support.
  Partial support (one root, unverified provenance) is
  ``INSUFFICIENT`` with the exact missing premise named --
  not a weaker grade of supported.
- ``confidence_status`` is categorical only.  No numeric
  probability is assigned anywhere in this module; counts
  of roots / records are counts, not probabilities.
- ``verification_status`` is ``"UNVERIFIED"`` unless the
  caller asks for gate validation
  (``validate_with_gate=True``), in which case it is the
  validation gate's decision on the conclusion text.  The
  gate checks contract consistency, not truth and not
  model scope: a gate ``PASS`` next to an ``OUT_OF_MODEL``
  conclusion means the text is well-formed, nothing more.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Union

from .haru_gate import gate_observation
from .haru_language import analyze
from .haru_memory import HaruMemory
from .haru_provenance import (
    Observation,
    ObservationLike,
    ProvenanceNode,
    as_observation,
    dependency_roots,
)
from .haru_reason import (
    SUPPORTS,
    UNIDENTIFIED as _VERIFY_UNIDENTIFIED,
    causal_marker_in,
    verify,
)
from .haru_structure import claim_object_key, effective_time_words, \
    predicate_core
from .haru_types import evidence_id_for

__all__ = [
    "BackwardResult",
    "explain",
    "explain_from_knowledge",
    "SUPPORTED",
    "CONTESTED",
    "CONTRADICTED",
    "INSUFFICIENT",
    "UNIDENTIFIED",
    "OUT_OF_MODEL",
]

SUPPORTED = "SUPPORTED"
CONTESTED = "CONTESTED"
CONTRADICTED = "CONTRADICTED"
INSUFFICIENT = "INSUFFICIENT"
UNIDENTIFIED = "UNIDENTIFIED"
OUT_OF_MODEL = "OUT_OF_MODEL"

_HELD_KINDS = ("reported", "conditional", "uncertain")


@dataclass(frozen=True)
class BackwardResult:
    """Backward explanation of one conclusion.

    ``premises`` are the premises the conclusion requires
    (whether or not they are met); ``unresolved_dependencies``
    -- also exposed as ``missing_premises`` -- are the ones
    still missing.  Evidence fields carry claim evidence ids
    exactly as ``verify`` reports them.
    """

    conclusion: str
    confidence_status: str
    premises: tuple[str, ...] = ()
    supporting_evidence: tuple[str, ...] = ()
    counterevidence: tuple[str, ...] = ()
    held_evidence: tuple[str, ...] = ()
    derivation_path: tuple[str, ...] = ()
    unresolved_dependencies: tuple[str, ...] = ()
    verification_status: str = "UNVERIFIED"
    verdict_status: str = ""
    accepted: bool = False
    support_roots: tuple[str, ...] = ()
    counter_roots: tuple[str, ...] = ()
    independent_support_count: int = 0
    unverified_support_ids: tuple[str, ...] = ()
    unknown_evidence: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    causal_claim: bool = False

    @property
    def missing_premises(self) -> tuple[str, ...]:
        """Alias of ``unresolved_dependencies``."""
        return self.unresolved_dependencies

    def to_dict(self) -> dict[str, Any]:
        return {
            "conclusion": self.conclusion,
            "confidence_status": self.confidence_status,
            "premises": list(self.premises),
            "supporting_evidence": list(self.supporting_evidence),
            "counterevidence": list(self.counterevidence),
            "held_evidence": list(self.held_evidence),
            "derivation_path": list(self.derivation_path),
            "unresolved_dependencies":
                list(self.unresolved_dependencies),
            "missing_premises": list(self.missing_premises),
            "verification_status": self.verification_status,
            "verdict_status": self.verdict_status,
            "accepted": self.accepted,
            "support_roots": list(self.support_roots),
            "counter_roots": list(self.counter_roots),
            "independent_support_count":
                self.independent_support_count,
            "unverified_support_ids":
                list(self.unverified_support_ids),
            "unknown_evidence": list(self.unknown_evidence),
            "assumptions": list(self.assumptions),
            "causal_claim": self.causal_claim,
        }


def _counter_roots(observations: list[Observation],
                   counter_evidence_ids: tuple[str, ...],
                   ) -> tuple[str, ...]:
    """Verified roots behind the counterevidence.

    ``verify`` reports counterevidence claim ids but not
    their roots; map those ids back to the observations
    carrying them and run the same dependency-root analysis
    ``verify`` uses for support, so neither side is counted
    by a different rule.
    """
    if not counter_evidence_ids:
        return ()
    wanted = set(counter_evidence_ids)
    record_ids: list[str] = []
    for observation in observations:
        result = analyze(observation.text)
        if any(c.evidence_id in wanted for c in result.claims):
            record_id = evidence_id_for(
                observation.text, 0, len(observation.text))
            if record_id not in record_ids:
                record_ids.append(record_id)
    nodes = [
        ProvenanceNode(
            record_id=evidence_id_for(o.text, 0, len(o.text)),
            provenance=o.provenance)
        for o in observations]
    analysis = dependency_roots(nodes, record_ids)
    return tuple(sorted(analysis.verified_roots))


def explain(conclusion_text: str,
            observations: Iterable[ObservationLike],
            *, validate_with_gate: bool = False) -> BackwardResult:
    """Explain what a conclusion requires and what is missing.

    ``observations`` are plain strings (unspecified
    provenance) or ``Observation`` objects with declared
    source / derivation, exactly as in ``verify``.
    """
    if not isinstance(conclusion_text, str):
        raise ValueError("conclusion text must be a string")
    obs = [as_observation(o) for o in observations]
    verdict = verify(conclusion_text, obs)

    verification_status = "UNVERIFIED"
    if validate_with_gate:
        verification_status = gate_observation(
            conclusion_text).decision

    derivation: list[str] = [
        f"conclusion: {conclusion_text!r}",
        "working backwards: state required premises, then "
        "search observations for support and counterevidence",
    ]
    premises: list[str] = []
    unresolved: list[str] = []

    causal_marker = causal_marker_in(conclusion_text)
    result = analyze(conclusion_text)
    direct = [c for c in result.claims
              if c.kind in ("asserted", "negated")]
    held_conclusion = [c for c in result.claims
                       if c.kind in _HELD_KINDS]

    if causal_marker is not None:
        status = OUT_OF_MODEL
        premises.append(
            "a causal model that can evaluate causation; "
            "this layer does not have one")
        unresolved.append(
            f"causal marker {causal_marker!r} present: "
            "causation is out of model, and temporal order / "
            "co-occurrence is never causal evidence")
        unresolved.append(
            "restate as a non-causal single-claim conclusion "
            "to explain what was observed, without claiming "
            "why")
    elif len(direct) > 1 or (direct and held_conclusion):
        status = OUT_OF_MODEL
        listed = "; ".join(
            f"{c.kind}: {c.span.text}"
            for c in result.claims if c.kind != "unknown")
        premises.append(
            "exactly one asserted/negated claim per "
            "conclusion (single-claim scope)")
        unresolved.append(
            "multi-claim conclusion is out of model; no part "
            f"is dropped silently: [{listed}]")
        unresolved.extend(
            f"explain separately as its own single-claim "
            f"conclusion: {c.span.text!r}"
            for c in result.claims if c.kind != "unknown")
    elif not direct and held_conclusion:
        status = OUT_OF_MODEL
        premises.append(
            "a testable asserted/negated conclusion, not a "
            "held one")
        unresolved.append(
            "conclusion itself is held (reported/conditional/"
            "uncertain); held material is never upgraded to "
            "an assertion, in conclusions or in evidence")
    elif verdict.status == _VERIFY_UNIDENTIFIED or not direct \
            or direct[0].subject is None:
        status = UNIDENTIFIED
        premises.append(
            "an identified conclusion subject; subjects are "
            "never invented")
        unresolved.append(
            verdict.acceptance_reason
            or "no identified asserted/negated claim")
    else:
        claim = direct[0]
        content = predicate_core(claim)
        obj = claim_object_key(claim)
        times = effective_time_words(result, claim)
        premises.extend([
            "direct asserted/negated observation matching "
            f"subject={claim.subject!r} content={content!r} "
            f"object={obj!r} polarity={claim.polarity} "
            f"time={times!r} exactly (held evidence never "
            "counts as this premise)",
            "support spanning at least two verified "
            "independent dependency roots (same source or "
            "derived republication counts once; unspecified "
            "provenance counts zero)",
            "no counterevidence: no opposite-polarity direct "
            "observation matching the same subject, content, "
            "object and time",
        ])
        derivation.append(
            f"required premises: {len(premises)} "
            "(direct match, >=2 verified roots, no "
            "counterevidence)")

        if verdict.counterevidence_ids:
            status = CONTESTED if verdict.supporting_evidence_ids \
                else CONTRADICTED
            unresolved.append(
                "resolution of counterevidence "
                f"{list(verdict.counterevidence_ids)}: "
                "opposite-polarity direct evidence is present "
                "and held ambiguous; it is never resolved by "
                "root count or vote -- a correction/"
                "supersession or explicit time separation "
                "would be needed")
        elif verdict.status == SUPPORTS and verdict.accepted:
            status = SUPPORTED
        elif verdict.status == SUPPORTS:
            status = INSUFFICIENT
        else:
            status = INSUFFICIENT

        if status != SUPPORTED:
            if not verdict.supporting_evidence_ids:
                if verdict.held_evidence_ids:
                    unresolved.append(
                        "a direct asserted/negated observation: "
                        "only held evidence matches "
                        f"{list(verdict.held_evidence_ids)} "
                        "(hearsay / conditional / speculation / "
                        "time-mismatched), and held evidence is "
                        "never upgraded to direct observation")
                else:
                    unresolved.append(
                        "a direct asserted/negated observation "
                        f"matching subject={claim.subject!r} "
                        f"content={content!r} object={obj!r}; "
                        "none is present in the observations")
            if verdict.unverified_support_ids:
                unresolved.append(
                    "specified provenance for the supporting "
                    "records: independence of "
                    f"{list(verdict.unverified_support_ids)} is "
                    "unverified (unspecified or externally "
                    "derived) and counts zero, never assumed "
                    "independent")
            if verdict.independent_support_count < 2:
                existing = (", ".join(verdict.support_roots)
                            or "none")
                unresolved.append(
                    "a second verified independent dependency "
                    "root of support (currently "
                    f"{verdict.independent_support_count}: "
                    f"{existing}); another record from the same "
                    "source, or one derived from it, would not "
                    "count")
            if verdict.time_mismatched_evidence_ids:
                unresolved.append(
                    "an observation whose explicit time words "
                    f"match the conclusion's {times!r}: "
                    "time-mismatched evidence "
                    f"{list(verdict.time_mismatched_evidence_ids)}"
                    " is held, neither support nor "
                    "counterevidence")

    derivation.extend(
        f"verify: {step}" for step in verdict.inference_path)
    derivation.append(
        "counterevidence search: "
        + (f"found {list(verdict.counterevidence_ids)}"
           if verdict.counterevidence_ids
           else "none found in the observations"))
    derivation.append(
        "independence: "
        f"{verdict.independent_support_count} verified "
        f"support root(s) {list(verdict.support_roots)}; "
        "same source / derived records counted once, "
        "unspecified provenance counted zero")
    if unresolved:
        derivation.append(
            f"abstaining as {status}: "
            f"{len(unresolved)} unresolved dependenc"
            f"{'y' if len(unresolved) == 1 else 'ies'} remain")
    else:
        derivation.append(
            "all required premises met; SUPPORTED means the "
            "evidence bar is met, not that the conclusion is "
            "true")

    return BackwardResult(
        conclusion=conclusion_text,
        confidence_status=status,
        premises=tuple(premises),
        supporting_evidence=verdict.supporting_evidence_ids,
        counterevidence=verdict.counterevidence_ids,
        held_evidence=verdict.held_evidence_ids,
        derivation_path=tuple(derivation),
        unresolved_dependencies=tuple(unresolved),
        verification_status=verification_status,
        verdict_status=verdict.status,
        accepted=verdict.accepted,
        support_roots=verdict.support_roots,
        counter_roots=_counter_roots(
            obs, verdict.counterevidence_ids),
        independent_support_count=verdict.independent_support_count,
        unverified_support_ids=verdict.unverified_support_ids,
        unknown_evidence=verdict.unknown_evidence_ids,
        assumptions=verdict.assumptions,
        causal_claim=False,
    )


def explain_from_knowledge(
        source: Union[Any, HaruMemory],
        conclusion_text: str,
        *, validate_with_gate: bool = False) -> BackwardResult:
    """Explain a conclusion against a knowledge base's live view.

    ``source`` is a ``KnowledgeBase`` (its ``observations()``
    live view is used) or a bare ``HaruMemory`` (live =
    non-duplicate, non-superseded records, computed from the
    public record fields).  Superseded and duplicate records
    cannot be cited as evidence; held records are present
    and remain held, never support.
    """
    observations_method = getattr(source, "observations", None)
    if callable(observations_method):
        observations = observations_method()
    elif isinstance(source, HaruMemory):
        superseded = {r.supersedes for r in source.records
                      if r.supersedes}
        observations = [
            Observation(text=r.source_text,
                        provenance=r.provenance)
            for r in source.records
            if not r.is_duplicate
            and r.record_id not in superseded
        ]
    else:
        raise ValueError(
            "source must be a KnowledgeBase or HaruMemory, not "
            f"{type(source).__name__}")
    return explain(conclusion_text, observations,
                   validate_with_gate=validate_with_gate)
