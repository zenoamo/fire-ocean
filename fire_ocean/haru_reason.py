"""HARU reasoning layer (layer 3b): hypothesis verification.

New implementation, started 2026-12-14; see ``docs/haru.md``
for the honest status.  Builds on layers 1-3a; nothing here
is a restoration.

``verify(hypothesis, observations)`` classifies the evidence
for a hypothesis claim as SUPPORTS / CONTRADICTS /
INSUFFICIENT_EVIDENCE / UNIDENTIFIED / OUT_OF_MODEL, always
with evidence ids, an inference path, assumptions, and
counterevidence.  Hard rules, enforced and tested:

- Negation is never flipped: a negated observation counts
  against a positive hypothesis, for a negative one.
- Hearsay, conditional, and speculative (uncertain)
  observations are never upgraded to direct observation;
  matching held claims yield INSUFFICIENT_EVIDENCE, with the
  held evidence listed.
- Temporal order and co-occurrence are never causal.  A
  causal hypothesis (だから / ので / ため / による / によって /
  おかげで / せいで / reason-から / 原因 ...) is OUT_OF_MODEL:
  this layer does not evaluate causation, and
  ``causal_claim`` is always ``False``.  Origin から
  (東京から来た) is not a causal marker.
- Matching is exact on subject, predicate core, and object:
  本を読んだ is not supported by 新聞を読んだ, and an
  unspecified object matches only an unspecified object
  (never a wildcard).
- Time must match exactly: support/counterevidence count
  only when the observation's explicit time words equal the
  hypothesis's (both untimed, or the same time words).
  Time-mismatched matching evidence is held and listed,
  never counterevidence and never acceptance support.
- A hypothesis with more than one asserted/negated claim
  (or held claims alongside one) is OUT_OF_MODEL with the
  claims listed; extra claims are never silently dropped.
- Unknown observation claims appear in the verdict trace
  (``unknown_evidence_ids``), never vanish.
- No new cause candidates are invented; only claims present
  in the observations are matched.
- Independence is counted by dependency roots, not texts:
  two records from source X are one root, a republication
  derived from X is still one root, X + independent Y is
  two.  Unspecified provenance is unverified independence
  and counts zero toward acceptance, never assumed
  independent.  Observations may be plain strings
  (unspecified provenance) or ``Observation`` objects with
  declared source / derivation.  Declared roots are then
  strengthened by ``analyze_independence`` over the
  observation texts: a near-duplicate republication under
  a different ``source_id`` (no declared derivation) is a
  suspicion cluster contributing ZERO verified roots, so
  it cannot satisfy acceptance; genuinely distinct texts
  keep their roots, and honestly declared derivation is
  not punished (still one root, no suspicion).
- Acceptance rule: ``accepted`` is True only when the status
  is SUPPORTS, there is no counterevidence, and supporting
  claims span at least two verified (post-strengthening)
  dependency roots with no unverified/suspicious support.
  Otherwise ``accepted`` is False with the reason recorded.
  Acceptance here means "meets this layer's evidence bar",
  not "true".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional

from .haru_language import analyze
from .haru_provenance import (
    IndependenceRecord,
    ObservationLike,
    analyze_independence,
    as_observation,
)
from .haru_structure import (
    claim_object_key,
    effective_time_words,
    predicate_core,
)
from .haru_types import evidence_id_for

SUPPORTS = "SUPPORTS"
CONTRADICTS = "CONTRADICTS"
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
UNIDENTIFIED = "UNIDENTIFIED"
OUT_OF_MODEL = "OUT_OF_MODEL"

# Substring causal markers.  から is deliberately absent:
# it is causal only in connective position (雨が降ったから
# 家にいた / 来るから、待つ), not as origin (東京から来た).
# causal_marker_in is authoritative; a substring scan for
# から false-positives on origin phrases, so downstream
# checkers (the validation gate) must use the helper.
_CAUSAL_MARKERS = ("だから", "ので", "ため", "原因", "せいで",
                   "のせい", "おかげで", "なぜなら", "による",
                   "によって")
# Reason-から: predicate ending + から + consequent/comma/end.
# Origin から follows a noun (東京から/学校から/明日から)
# and is excluded by requiring a predicate-final character
# (た/だ/い/る/ない/ます/です) immediately before から.
_REASON_KARA = re.compile(
    r"(?:た|だ|い|る|ない|ます|です)から(?:、|。|$|[^、])")


def causal_marker_in(text: str) -> Optional[str]:
    """Causal marker in a hypothesis text, or ``None``."""
    for marker in _CAUSAL_MARKERS:
        if marker in text:
            return marker
    if _REASON_KARA.search(text):
        return "から"
    return None


@dataclass(frozen=True)
class HypothesisVerdict:
    """Verification result with full provenance."""

    hypothesis_text: str
    status: str
    supporting_evidence_ids: tuple[str, ...] = ()
    counterevidence_ids: tuple[str, ...] = ()
    held_evidence_ids: tuple[str, ...] = ()
    inference_path: tuple[str, ...] = ()
    assumptions: tuple[str, ...] = ()
    independence_note: str = ""
    independent_support_count: int = 0
    support_roots: tuple[str, ...] = ()
    unverified_support_ids: tuple[str, ...] = ()
    unknown_evidence_ids: tuple[str, ...] = ()
    time_mismatched_evidence_ids: tuple[str, ...] = ()
    accepted: bool = False
    acceptance_reason: str = ""
    causal_claim: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_text": self.hypothesis_text,
            "status": self.status,
            "supporting_evidence_ids":
                list(self.supporting_evidence_ids),
            "counterevidence_ids": list(self.counterevidence_ids),
            "held_evidence_ids": list(self.held_evidence_ids),
            "inference_path": list(self.inference_path),
            "assumptions": list(self.assumptions),
            "independence_note": self.independence_note,
            "independent_support_count": self.independent_support_count,
            "support_roots": list(self.support_roots),
            "unverified_support_ids":
                list(self.unverified_support_ids),
            "unknown_evidence_ids":
                list(self.unknown_evidence_ids),
            "time_mismatched_evidence_ids":
                list(self.time_mismatched_evidence_ids),
            "accepted": self.accepted,
            "acceptance_reason": self.acceptance_reason,
            "causal_claim": self.causal_claim,
        }


def verify(hypothesis_text: str,
           observations: list[ObservationLike]) -> HypothesisVerdict:
    """Verify a hypothesis against observation texts."""
    path: list[str] = []
    assumptions = [
        "exact-name subject matching only; no synonym merging",
        "predicate-core normalization is a surface heuristic",
    ]

    causal_marker = causal_marker_in(hypothesis_text)
    if causal_marker is not None:
        return HypothesisVerdict(
            hypothesis_text=hypothesis_text, status=OUT_OF_MODEL,
            inference_path=(
                f"causal marker {causal_marker!r} present in "
                "hypothesis",
                "temporal order / co-occurrence is never causal",
                "causation is not evaluated by this layer"),
            assumptions=tuple(assumptions),
            acceptance_reason="causal hypotheses are out of model",
        )

    hyp_result = analyze(hypothesis_text)
    hyp_claims = [c for c in hyp_result.claims
                  if c.kind in ("asserted", "negated")]
    if not hyp_claims:
        kinds = [c.kind for c in hyp_result.claims]
        if hyp_result.unresolved_references:
            status, why = UNIDENTIFIED, \
                "hypothesis subject is an unresolved reference"
        elif kinds and all(k in ("reported", "conditional",
                                 "uncertain") for k in kinds):
            status, why = OUT_OF_MODEL, \
                "hypothesis itself is held (reported/conditional/" \
                "uncertain), not a testable assertion"
        else:
            status, why = UNIDENTIFIED, \
                "no asserted/negated claim could be extracted"
        return HypothesisVerdict(
            hypothesis_text=hypothesis_text, status=status,
            inference_path=(why,), assumptions=tuple(assumptions),
            acceptance_reason=why)

    # Multi-claim hypotheses are out of model: evaluating
    # only the first claim would silently drop the rest,
    # including counterevidence inside the hypothesis itself.
    held_hyp = [c for c in hyp_result.claims
                if c.kind in ("reported", "conditional",
                              "uncertain")]
    if len(hyp_claims) > 1 or held_hyp:
        listed = "; ".join(
            f"{c.kind}: {c.span.text}"
            for c in hyp_result.claims
            if c.kind != "unknown")
        why = ("hypothesis contains multiple claims; this layer "
               "evaluates exactly one asserted/negated claim "
               f"and drops none silently: [{listed}]")
        return HypothesisVerdict(
            hypothesis_text=hypothesis_text, status=OUT_OF_MODEL,
            inference_path=(why,), assumptions=tuple(assumptions),
            acceptance_reason="multi-claim hypothesis is out "
                              "of model")

    hyp = hyp_claims[0]
    if hyp.subject is None:
        return HypothesisVerdict(
            hypothesis_text=hypothesis_text, status=UNIDENTIFIED,
            inference_path=("hypothesis subject is omitted; "
                            "never invented",),
            assumptions=tuple(assumptions),
            acceptance_reason="unidentified hypothesis subject")
    hyp_content = predicate_core(hyp)
    hyp_object = claim_object_key(hyp)
    hyp_time = effective_time_words(hyp_result, hyp)
    assumptions += [
        "object matching is exact; an unspecified object "
        "matches only an unspecified object",
        "time matching is exact; timed evidence does not "
        "decide an untimed hypothesis, or vice versa",
    ]
    path.append(f"hypothesis: subject={hyp.subject!r} "
                f"content={hyp_content!r} object={hyp_object!r} "
                f"polarity={hyp.polarity} time={hyp_time!r}")

    obs = [as_observation(o) for o in observations]
    supporting: list[str] = []
    counter: list[str] = []
    held: list[str] = []
    unknown_ids: list[str] = []
    time_mismatched: list[str] = []
    support_record_ids: list[str] = []
    subject_seen = False
    for observation in obs:
        record_id = evidence_id_for(
            observation.text, 0, len(observation.text))
        result = analyze(observation.text)
        for claim in result.claims:
            if claim.kind == "unknown":
                # A time-only clause (昨日、) is the following
                # claim's time segment, not unknown evidence;
                # every other unknown stays in the trace.
                if not (claim.time_words and claim.span.text
                        in claim.time_words):
                    if claim.evidence_id not in unknown_ids:
                        unknown_ids.append(claim.evidence_id)
                continue
            if claim.subject == hyp.subject:
                subject_seen = True
            matches = predicate_core(claim) == hyp_content \
                and claim.subject == hyp.subject \
                and claim_object_key(claim) == hyp_object
            if not matches:
                # Held claims often lack a clean subject/predicate
                # split (hearsay, conditions); list them as held
                # evidence when the span mentions subject+content
                # (+object, when the hypothesis specifies one).
                # They are never upgraded, only recorded.
                if claim.kind not in ("asserted", "negated") and \
                        hyp.subject in claim.span.text and \
                        hyp_content and hyp_content in claim.span.text \
                        and (hyp_object is None
                             or hyp_object in claim.span.text):
                    if claim.evidence_id not in held:
                        held.append(claim.evidence_id)
                continue
            if claim.kind not in ("asserted", "negated"):
                # reported/conditional/uncertain: held, never
                # upgraded.
                if claim.evidence_id not in held:
                    held.append(claim.evidence_id)
                continue
            claim_time = effective_time_words(result, claim)
            if set(claim_time) != set(hyp_time):
                # Time-mismatched evidence is held with the
                # reason recorded: never support, never
                # counterevidence.
                if claim.evidence_id not in held:
                    held.append(claim.evidence_id)
                if claim.evidence_id not in time_mismatched:
                    time_mismatched.append(claim.evidence_id)
                continue
            if claim.polarity == hyp.polarity:
                if claim.evidence_id not in supporting:
                    supporting.append(claim.evidence_id)
                if record_id not in support_record_ids:
                    support_record_ids.append(record_id)
            else:
                if claim.evidence_id not in counter:
                    counter.append(claim.evidence_id)
    if time_mismatched:
        path.append(
            "time-mismatched matching evidence held (explicit "
            "time words differ from the hypothesis); it is "
            "neither support nor counterevidence: "
            + ", ".join(time_mismatched))
    if unknown_ids:
        path.append(
            "unknown observation claims retained in trace, "
            "not counted as evidence: " + ", ".join(unknown_ids))

    # Strengthened independence: declared dependency roots
    # downgraded by content suspicion.  A near-duplicate
    # republication under a fresh source_id contributes zero
    # verified roots (its independence is UNVERIFIED, listed
    # in unverified_support_ids); distinct texts and honestly
    # declared derivation keep their declared roots.
    records = [
        IndependenceRecord(
            record_id=evidence_id_for(o.text, 0, len(o.text)),
            text=o.text, provenance=o.provenance)
        for o in obs]
    analysis = analyze_independence(
        records, selected_record_ids=support_record_ids)
    support_roots = tuple(sorted(analysis.verified_roots))
    unverified_support = analysis.unverified_record_ids
    suspicious_support = analysis.suspicious_record_ids
    independent = len(support_roots)
    note = ("independent support = verified dependency roots "
            "after near-duplicate strengthening; same-source "
            "and derived records count once, unspecified "
            "provenance counts zero (unverified), and a "
            "near-duplicate republication under a different "
            "source_id contributes zero verified roots "
            "(suspicion, not proof of copying)")
    for flag in analysis.flags:
        path.append(
            f"independence suspicion ({flag.kind}): supporting "
            f"records {list(flag.record_ids)} from sources "
            f"{list(flag.source_ids)} are near-duplicates"
            + (f" (similarity {flag.similarity:.3f})"
               if flag.similarity is not None else "")
            + "; that root counts zero toward acceptance")
    if counter:
        status = CONTRADICTS
        path.append("opposite-polarity asserted/negated evidence "
                    "present; negation is never flipped")
    elif supporting:
        status = SUPPORTS
        path.append("matching asserted/negated evidence with "
                    "matching polarity")
    elif held:
        status = INSUFFICIENT_EVIDENCE
        path.append("only held evidence matches (hearsay / "
                    "conditional / speculation / time-mismatched); "
                    "never upgraded to direct observation")
    elif not subject_seen:
        status = INSUFFICIENT_EVIDENCE
        path.append("hypothesis subject never observed")
    else:
        status = INSUFFICIENT_EVIDENCE
        path.append("subject observed, but no matching content")

    accepted = False
    if status == SUPPORTS and not counter and independent >= 2 \
            and not unverified_support:
        accepted = True
        reason = ("meets evidence bar: >=2 independent dependency "
                  "roots of support, no counterevidence")
    elif status == SUPPORTS and suspicious_support:
        reason = ("near-duplicate supporting texts under "
                  "different source_ids without declared "
                  "derivation; independence unverified "
                  "(possible republication), suspicious root "
                  "counts zero verified roots, never assumed "
                  "independent")
    elif status == SUPPORTS and unverified_support:
        reason = ("supporting provenance unspecified or externally "
                  "derived; independence unverified, never assumed")
    elif status == SUPPORTS:
        reason = (f"only {independent} independent dependency "
                  "root(s) of support; acceptance requires >=2")
    else:
        reason = f"status is {status}, not SUPPORTS"

    return HypothesisVerdict(
        hypothesis_text=hypothesis_text, status=status,
        supporting_evidence_ids=tuple(supporting),
        counterevidence_ids=tuple(counter),
        held_evidence_ids=tuple(held),
        inference_path=tuple(path),
        assumptions=tuple(assumptions),
        independence_note=note,
        independent_support_count=independent,
        support_roots=support_roots,
        unverified_support_ids=unverified_support,
        unknown_evidence_ids=tuple(unknown_ids),
        time_mismatched_evidence_ids=tuple(time_mismatched),
        accepted=accepted, acceptance_reason=reason,
        causal_claim=False,
    )
