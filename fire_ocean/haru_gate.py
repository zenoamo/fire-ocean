"""HARU validation gate: independent re-check before admission.

New implementation, started 2026-12-14; see ``docs/haru.md``
for the honest status.  The gate sits between reasoning
(layer 3) and memory / relation-graph admission (layer 4 and
beyond).  Its job is not to trust upstream layers: every
invariant it can inspect is recomputed or re-derived here --
span integrity, evidence ids, contract fields, no-upgrade
rules, reference discipline, independence accounting,
contradiction honesty, order invariance, and preservation of
unknowns/ambiguity.

Recomputation, not spot-checking: ``validate_language_result``
re-runs ``analyze(text)`` and requires an exact match (claim
subclass types, kinds from a whitelist, every field of
claims / unknowns / ambiguous / unresolved references /
relation proposals), so omission, kind renaming, span
trimming to drop a cue, and fabricated pronoun resolution
all FAIL.  ``validate_structure`` recomputes ``organize``
from the language result (or supplied text); with neither
supplied it is UNVERIFIED, never PASS on the structure
alone.  ``validate_memory`` re-analyzes every record text
and recomputes claims, time words, duplicate and supersedes
state.  ``validate_verification`` recomputes
support/counter/held/unknown/time-mismatched evidence from
the observations (object + time + kind rules matching
``haru_reason``) and requires set equality with the verdict,
so counterevidence omission FAILs.  Malformed fields
(wrong-typed confidence/subject/span/...) FAIL; the gate
does not raise on tampered objects.

Decision semantics, strictly separated:

- ``PASS``: the check ran and the invariant holds.
- ``FAIL``: the check ran and the invariant is violated.
- ``HOLD``: invariants hold, but held material (unknown,
  ambiguous, unresolved reference, claimless text, or an
  unresolved contradiction inside one observation) blocks
  admission as settled evidence.
- ``UNVERIFIED``: the check could not be run from the object
  given.  Never counted as success.
- ``NA``: the check does not apply (e.g. no references).
  Excluded from pass counts; counts are reported explicitly.

Overall decision: FAIL if any check fails, else HOLD if any
check holds, else UNVERIFIED if any check is unverified, else
PASS.  ``admit_to_memory`` adds to memory only on overall
PASS; FAIL / HOLD / UNVERIFIED leave memory unchanged.
There is no gate bypass: ``HaruMemory.add`` /
``add_correction`` / ``restore`` run this same gate.

The gate checks invariants, not truth.  A PASS means the
object is internally consistent with HARU contracts under the
closed cue grammar; it does not mean the claim is true.
``source_id`` declarations are self-declared and checkpoints
carry no authenticity/signature; the gate cannot verify
either (see ``haru_provenance`` / ``haru_memory``).
"""

from __future__ import annotations

import itertools
import re
from collections import Counter
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any, Iterable, Optional

from .haru_context import (
    HaruContext,
    IntegratedClaim,
    detect_contradictions,
    integrate,
    sampled_permutations,
)
from .haru_independent import validate_independent
from .haru_language import (
    DOUBLE_NEGATION_CUES,
    HARU_LANGUAGE_ID,
    PRONOUNS,
    analyze,
    condition_cue_in,
    embedded_negation_cues_in,
    fiction_framing_in,
    figurative_cues_in,
    hearsay_cues_in,
    metaphor_suspect_cues_in,
    modality_cues_in,
    negation_cues_in,
    opinion_cues_in,
    wish_cues_in,
)
from .haru_provenance import (
    IndependenceRecord,
    ObservationLike,
    Provenance,
    analyze_independence,
    as_observation,
    expected_duplicate_of,
    record_dependency_roots,
)
from .haru_reason import HypothesisVerdict, causal_marker_in, verify
from .haru_structure import (
    HaruStructure,
    claim_object_key,
    effective_time_words,
    normalized_claim_key,
    organize,
    predicate_core,
)
from .haru_types import (
    AssertedClaim,
    Claim,
    ConditionalClaim,
    HaruLanguageResult,
    NegatedClaim,
    RelationProposal,
    ReportedClaim,
    UncertainClaim,
    Unknown,
    evidence_id_for,
)

PASS = "PASS"
FAIL = "FAIL"
UNVERIFIED = "UNVERIFIED"
HOLD = "HOLD"
NA = "NA"

_ALLOWED_RELATIONS = ("temporally_after", "under_condition",
                      "reports", "cause_refused")
# Kind whitelist with exact subclass type and allowed
# polarities: reported content is +/-1 by content;
# conditional/uncertain held content is -1 (scoped negation)
# or 0 (unsigned).  Any other kind (e.g. "fact") FAILs.
_KIND_TYPES = {
    "asserted": AssertedClaim,
    "reported": ReportedClaim,
    "conditional": ConditionalClaim,
    "negated": NegatedClaim,
    "uncertain": UncertainClaim,
    "unknown": Unknown,
}
_KIND_POLARITIES = {
    "asserted": {1},
    "negated": {-1},
    "reported": {-1, 1},
    "conditional": {-1, 0},
    "uncertain": {-1, 0},
    "unknown": {0},
}
_KIND_MODALITY = {
    "asserted": "asserted",
    "negated": "asserted",
    "reported": "reported",
    "conditional": "conditional",
    "uncertain": "uncertain",
    "unknown": "held",
}


@dataclass(frozen=True)
class GateCheck:
    """One independently falsifiable gate check."""

    name: str
    status: str  # PASS | FAIL | UNVERIFIED | HOLD | NA
    reason: str = ""
    evidence_ids: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "reason": self.reason,
            "evidence_ids": list(self.evidence_ids),
        }


@dataclass(frozen=True)
class GateReport:
    """Gate decision plus every check that produced it."""

    decision: str  # PASS | FAIL | UNVERIFIED | HOLD
    checks: tuple[GateCheck, ...]
    admitted: bool = False
    record_evidence_id: Optional[str] = None
    record_id: Optional[str] = None

    @property
    def counts(self) -> dict[str, int]:
        counts = {PASS: 0, FAIL: 0, UNVERIFIED: 0, HOLD: 0, NA: 0}
        for check in self.checks:
            counts[check.status] = counts.get(check.status, 0) + 1
        counts["total"] = len(self.checks)
        # N/A checks are excluded from the applicable/pass base.
        counts["applicable"] = len(self.checks) - counts[NA]
        return counts

    def check(self, name: str) -> Optional[GateCheck]:
        for check in self.checks:
            if check.name == name:
                return check
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "admitted": self.admitted,
            "record_evidence_id": self.record_evidence_id,
            "record_id": self.record_id,
            "counts": self.counts,
            "checks": [c.to_dict() for c in self.checks],
        }


class GateRefusal(Exception):
    """Raised when a gated admission path refuses an observation.

    Carries the full ``GateReport``; memory is unchanged.
    """

    def __init__(self, report: GateReport) -> None:
        super().__init__(
            f"gate {report.decision}: admission refused")
        self.report = report


def _report(checks: Iterable[GateCheck], admitted: bool = False,
            record_evidence_id: Optional[str] = None) -> GateReport:
    checks = tuple(checks)
    statuses = {c.status for c in checks}
    if FAIL in statuses:
        decision = FAIL
    elif HOLD in statuses:
        decision = HOLD
    elif UNVERIFIED in statuses:
        decision = UNVERIFIED
    else:
        decision = PASS
    return GateReport(decision=decision, checks=checks,
                      admitted=admitted,
                      record_evidence_id=record_evidence_id)


def _ok(name: str, reason: str = "",
        ids: Iterable[str] = ()) -> GateCheck:
    return GateCheck(name, PASS, reason, tuple(ids))


def _bad(name: str, reason: str,
         ids: Iterable[str] = ()) -> GateCheck:
    return GateCheck(name, FAIL, reason, tuple(ids))


def _na(name: str, reason: str) -> GateCheck:
    return GateCheck(name, NA, reason)


def _unverified(name: str, reason: str,
                ids: Iterable[str] = ()) -> GateCheck:
    return GateCheck(name, UNVERIFIED, reason, tuple(ids))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


# ---------------------------------------------------------------------------
# Exact recomputation comparison
# ---------------------------------------------------------------------------

def _exact_mismatches(actual: Any, expected: Any,
                      path: str) -> list[str]:
    """Field-by-field exact match; types must match exactly.

    ``0.0`` is not ``0``, ``True`` is not ``1``, a list is not
    a tuple, and a claim subclass is not its base class --
    tampering that ``==`` would wave through is caught.
    Extra attributes smuggled onto a dataclass instance
    (e.g. ``epistemic_probability``) are mismatches.
    """
    if type(actual) is not type(expected):
        return [f"{path}: type {type(actual).__name__} != "
                f"recomputed {type(expected).__name__}"]
    if is_dataclass(expected):
        mismatches: list[str] = []
        field_names = {f.name for f in fields(expected)}
        try:
            extra = set(vars(actual)) - field_names
        except TypeError:
            extra = set()
        if extra:
            mismatches.append(
                f"{path}: unexpected attributes {sorted(extra)}")
        for f in fields(expected):
            mismatches.extend(_exact_mismatches(
                getattr(actual, f.name, None),
                getattr(expected, f.name),
                f"{path}.{f.name}"))
        return mismatches
    if isinstance(expected, tuple):
        if len(actual) != len(expected):
            return [f"{path}: {len(actual)} item(s) != "
                    f"recomputed {len(expected)}"]
        mismatches = []
        for i, (a, e) in enumerate(zip(actual, expected)):
            mismatches.extend(
                _exact_mismatches(a, e, f"{path}[{i}]"))
        return mismatches
    if isinstance(expected, dict):
        if set(actual) != set(expected):
            return [f"{path}: keys {sorted(map(str, actual))} != "
                    f"recomputed {sorted(map(str, expected))}"]
        mismatches = []
        for key in expected:
            mismatches.extend(_exact_mismatches(
                actual[key], expected[key], f"{path}[{key!r}]"))
        return mismatches
    if actual != expected:
        return [f"{path}: {actual!r} != recomputed {expected!r}"]
    return []


def _language_mismatches(text: Any,
                         result: Any) -> list[str]:
    if not isinstance(text, str):
        return ["source text is not a string"]
    if not isinstance(result, HaruLanguageResult):
        return ["result is not a HaruLanguageResult"]
    expected = analyze(text)
    mismatches: list[str] = []
    for name in ("language_id", "source_text", "claims",
                 "relation_proposals", "unresolved_references",
                 "ambiguous", "unknowns", "discovered_rules",
                 "hypothesis_accepted", "causal_claim"):
        mismatches.extend(_exact_mismatches(
            getattr(result, name, None),
            getattr(expected, name), name))
    try:
        extra = set(vars(result)) - {
            f.name for f in fields(HaruLanguageResult)}
    except TypeError:
        extra = set()
    if extra:
        mismatches.append(
            f"result: unexpected attributes {sorted(extra)}")
    return mismatches


def _structure_mismatches(structure: Any,
                          expected: HaruStructure) -> list[str]:
    if not isinstance(structure, HaruStructure):
        return ["structure is not a HaruStructure"]
    mismatches: list[str] = []
    for name in ("source_text", "claims", "claims_by_kind",
                 "entities", "references", "relations",
                 "ambiguity_registry", "duplicate_groups"):
        mismatches.extend(_exact_mismatches(
            getattr(structure, name, None),
            getattr(expected, name), name))
    try:
        extra = set(vars(structure)) - {
            f.name for f in fields(HaruStructure)}
    except TypeError:
        extra = set()
    if extra:
        mismatches.append(
            f"structure: unexpected attributes {sorted(extra)}")
    return mismatches


# ---------------------------------------------------------------------------
# Shared claim-level checks
# ---------------------------------------------------------------------------

def _as_tuple(value: Any) -> tuple:
    return value if isinstance(value, tuple) else ()


def _span_bearing(result: HaruLanguageResult) -> list[Any]:
    items: list[Any] = []
    seen: set[int] = set()
    for item in (*_as_tuple(result.claims),
                 *_as_tuple(result.unresolved_references),
                 *_as_tuple(result.ambiguous),
                 *_as_tuple(result.unknowns)):
        if id(item) not in seen:
            seen.add(id(item))
            items.append(item)
    return items


def _check_spans(source: str, items: Iterable[Any]) -> GateCheck:
    bad: list[str] = []
    reasons: list[str] = []
    for item in items:
        span = getattr(item, "span", None)
        evidence_id = getattr(item, "evidence_id", "?")
        if not isinstance(evidence_id, str):
            evidence_id = "?"
        if span is None:
            bad.append(evidence_id)
            reasons.append(f"{evidence_id}: missing span")
            continue
        start = getattr(span, "start", None)
        end = getattr(span, "end", None)
        span_text = getattr(span, "text", None)
        if not _is_int(start) or not _is_int(end) \
                or not isinstance(span_text, str):
            bad.append(evidence_id)
            reasons.append(
                f"{evidence_id}: malformed span "
                f"start={start!r} end={end!r} text type "
                f"{type(span_text).__name__}")
        elif not (0 <= start <= end <= len(source)):
            bad.append(evidence_id)
            reasons.append(
                f"{evidence_id}: span {start}:{end} "
                f"out of range for source length {len(source)}")
        elif source[start:end] != span_text:
            bad.append(evidence_id)
            reasons.append(
                f"{evidence_id}: span text {span_text!r} != "
                f"source[{start}:{end}] "
                f"{source[start:end]!r}")
    if bad:
        return _bad("span_integrity", "; ".join(reasons), bad)
    return _ok("span_integrity",
               "every span is an exact source substring")


def _check_evidence(source: str, items: Iterable[Any]) -> GateCheck:
    bad: list[str] = []
    reasons: list[str] = []
    for item in items:
        span = getattr(item, "span", None)
        evidence_id = getattr(item, "evidence_id", None)
        start = getattr(span, "start", None)
        end = getattr(span, "end", None)
        if span is None or not isinstance(evidence_id, str) \
                or not _is_int(start) or not _is_int(end):
            bad.append(str(evidence_id))
            reasons.append("missing/malformed span or evidence_id")
            continue
        expected = evidence_id_for(source, start, end)
        if evidence_id != expected:
            bad.append(evidence_id)
            reasons.append(
                f"evidence_id {evidence_id} != recomputed {expected}")
    if bad:
        return _bad("evidence_determinism", "; ".join(reasons), bad)
    return _ok("evidence_determinism",
               "every evidence_id recomputes from source+span")


def _held_cues_in(text: str) -> list[tuple[str, str]]:
    """(category, cue) held-status cues present in a span.

    Uses the language layer's position-restricted cue helpers,
    never substring scans: 買ってきた (verb て-form) is not
    hearsay, たらこ is not a condition, かもめ is not
    speculation.
    """
    found: list[tuple[str, str]] = []
    for cue in hearsay_cues_in(text):
        found.append(("hearsay", cue))
    for cue in modality_cues_in(text):
        found.append(("modality", cue))
    condition = condition_cue_in(text)
    if condition is not None:
        found.append(("condition", condition[0]))
    for cue in wish_cues_in(text):
        found.append(("wish", cue))
    for cue in figurative_cues_in(text):
        found.append(("figurative", cue))
    for cue in metaphor_suspect_cues_in(text):
        found.append(("metaphor_suspect", cue))
    for cue in opinion_cues_in(text):
        found.append(("opinion", cue))
    framing = fiction_framing_in(text)
    if framing is not None:
        found.append(("fiction_context", framing))
    for cue in DOUBLE_NEGATION_CUES:
        if cue in text:
            found.append(("double_negation", cue))
    if text.endswith(("か", "かな", "かね", "かしら", "？", "?")):
        found.append(("question", text[-1]))
    return found


def _check_claims(claims: Iterable[Claim]) -> list[GateCheck]:
    """Contract + no-upgrade checks over a claim tuple.

    Defensive: malformed field types FAIL, never raise.
    """
    if not isinstance(claims, (tuple, list)):
        return [_bad("claim_contracts",
                     "claims is not a tuple/list"),
                _bad("no_upgrade", "claims is not a tuple/list")]
    claims = tuple(claims)
    contract_bad: list[str] = []
    contract_reasons: list[str] = []
    upgrade_bad: list[str] = []
    upgrade_reasons: list[str] = []

    for claim in claims:
        kind = getattr(claim, "kind", None)
        evidence_id = getattr(claim, "evidence_id", "?")
        if not isinstance(evidence_id, str):
            evidence_id = "?"
        type_name = type(claim).__name__
        if type_name == "ObservedFact" or kind in (
                "observed_fact", "observedfact") \
                or getattr(claim, "modality", None) == "observed":
            contract_bad.append(evidence_id)
            contract_reasons.append(
                f"{evidence_id}: observed-fact type present")
        if kind not in _KIND_TYPES:
            contract_bad.append(evidence_id)
            contract_reasons.append(
                f"{evidence_id}: kind {kind!r} is not in the "
                f"claim-kind whitelist {sorted(_KIND_TYPES)}")
        elif type(claim) is not _KIND_TYPES[kind]:
            contract_bad.append(evidence_id)
            contract_reasons.append(
                f"{evidence_id}: kind {kind!r} on "
                f"{type_name}, must be "
                f"{_KIND_TYPES[kind].__name__}")
        if getattr(claim, "epistemic_probability", None) is not None:
            contract_bad.append(evidence_id)
            contract_reasons.append(
                f"{evidence_id}: epistemic_probability is set")
        if getattr(claim, "causal_claim", False):
            contract_bad.append(evidence_id)
            contract_reasons.append(
                f"{evidence_id}: causal_claim is True")
        confidence = getattr(claim, "confidence", None)
        if not isinstance(confidence, float) \
                or not (0.0 <= confidence <= 1.0):
            contract_bad.append(evidence_id)
            contract_reasons.append(
                f"{evidence_id}: confidence {confidence!r} is "
                f"not a float in [0, 1] (cue presence, not a "
                f"probability)")
        polarity = getattr(claim, "polarity", None)
        if not _is_int(polarity):
            contract_bad.append(evidence_id)
            contract_reasons.append(
                f"{evidence_id}: polarity {polarity!r} is not "
                f"an int")
        # Substring discipline: fields are source substrings.
        span = getattr(claim, "span", None)
        span_text = getattr(span, "text", None)
        if not isinstance(span_text, str):
            span_text = ""
            contract_bad.append(evidence_id)
            contract_reasons.append(
                f"{evidence_id}: span text is not a string")
        for field_name in ("subject", "predicate", "object",
                           "condition", "consequent", "source_hint",
                           "reason"):
            value = getattr(claim, field_name, None)
            if value is not None and not isinstance(value, str):
                contract_bad.append(evidence_id)
                contract_reasons.append(
                    f"{evidence_id}: {field_name} {value!r} is "
                    f"not a string")
            elif value is not None and field_name != "reason" \
                    and value not in span_text:
                contract_bad.append(evidence_id)
                contract_reasons.append(
                    f"{evidence_id}: {field_name} {value!r} is not "
                    f"a substring of its span")
        for field_name in ("cues", "time_words"):
            values = getattr(claim, field_name, None)
            if not isinstance(values, tuple) or not all(
                    isinstance(v, str) for v in values):
                contract_bad.append(evidence_id)
                contract_reasons.append(
                    f"{evidence_id}: {field_name} {values!r} is "
                    f"not a tuple of strings")
                continue
            for value in values:
                if value not in span_text:
                    contract_bad.append(evidence_id)
                    contract_reasons.append(
                        f"{evidence_id}: {field_name} entry "
                        f"{value!r} not in span")
        subject = getattr(claim, "subject", None)
        if isinstance(subject, str) and subject in PRONOUNS:
            upgrade_bad.append(evidence_id)
            upgrade_reasons.append(
                f"{evidence_id}: pronoun subject {subject!r} "
                f"treated as resolved subject")

        # Kind / polarity / modality consistency.
        if kind in _KIND_POLARITIES and _is_int(polarity) \
                and polarity not in _KIND_POLARITIES[kind]:
            upgrade_bad.append(evidence_id)
            upgrade_reasons.append(
                f"{evidence_id}: kind {kind} with polarity "
                f"{polarity}")
        modality = getattr(claim, "modality", None)
        if kind in _KIND_MODALITY \
                and modality != _KIND_MODALITY[kind]:
            upgrade_bad.append(evidence_id)
            upgrade_reasons.append(
                f"{evidence_id}: kind {kind} with modality "
                f"{modality!r}")

        held = _held_cues_in(span_text)
        negations = negation_cues_in(span_text)
        if kind in ("asserted", "negated"):
            # Direct claims must not carry held-status cues:
            # hearsay/conditional/speculation/question/wish and
            # double negation are never upgraded.
            for category, cue in held:
                upgrade_bad.append(evidence_id)
                upgrade_reasons.append(
                    f"{evidence_id}: {category} cue {cue!r} present "
                    f"but claim kind is {kind}")
            if kind == "asserted" and negations:
                upgrade_bad.append(evidence_id)
                upgrade_reasons.append(
                    f"{evidence_id}: negation cue "
                    f"{negations[0]!r} present but claim is "
                    f"asserted positive")
            if kind == "asserted" \
                    and embedded_negation_cues_in(span_text):
                upgrade_bad.append(evidence_id)
                upgrade_reasons.append(
                    f"{evidence_id}: embedded negation present "
                    f"but claim is asserted (held uncertain in "
                    f"the language layer)")
            if kind == "negated" and not negations:
                upgrade_bad.append(evidence_id)
                upgrade_reasons.append(
                    f"{evidence_id}: negated claim without a "
                    f"clause-final negation cue in its span")
        elif kind == "reported" and not hearsay_cues_in(span_text):
            upgrade_bad.append(evidence_id)
            upgrade_reasons.append(
                f"{evidence_id}: reported claim without hearsay cue")
        elif kind == "conditional" \
                and condition_cue_in(span_text) is None:
            upgrade_bad.append(evidence_id)
            upgrade_reasons.append(
                f"{evidence_id}: conditional claim without "
                f"condition cue")

    checks = []
    if contract_bad:
        checks.append(_bad("claim_contracts",
                           "; ".join(contract_reasons), contract_bad))
    else:
        checks.append(_ok(
            "claim_contracts",
            "kind whitelist + subclass types, no observed-fact "
            "type, no epistemic_probability, fields/cues are "
            "span substrings"))
    if upgrade_bad:
        checks.append(_bad("no_upgrade",
                           "; ".join(upgrade_reasons), upgrade_bad))
    else:
        checks.append(_ok(
            "no_upgrade",
            "hearsay/conditional/speculation/question/wish/"
            "negation status matches claim kind and polarity"))
    return checks


def _check_proposals(proposals: Iterable[Any],
                     known_ids: set[str]) -> GateCheck:
    if not isinstance(proposals, (tuple, list)):
        return _bad("relation_proposals",
                    "relation proposals is not a tuple/list")
    proposals = tuple(proposals)
    if not proposals:
        return _na("relation_proposals", "no relation proposals")
    bad: list[str] = []
    reasons: list[str] = []
    for proposal in proposals:
        source_id = getattr(proposal, "source_evidence_id", None)
        target_id = getattr(proposal, "target_evidence_id", None)
        ids = [i for i in (source_id, target_id)
               if isinstance(i, str)]
        if not isinstance(proposal, RelationProposal):
            bad.extend(ids)
            reasons.append(
                f"proposal is {type(proposal).__name__}, not "
                f"RelationProposal")
            continue
        if proposal.status != "PROPOSED" or proposal.executed:
            bad.extend(ids)
            reasons.append(
                f"{proposal.relation}: status={proposal.status!r} "
                f"executed={proposal.executed}")
        if proposal.relation not in _ALLOWED_RELATIONS:
            bad.extend(ids)
            reasons.append(
                f"relation {proposal.relation!r} is not an allowed "
                f"proposal (causation is never proposed as fact)")
        for evidence_id in ids:
            if known_ids and evidence_id not in known_ids:
                bad.append(evidence_id)
                reasons.append(
                    f"proposal endpoint {evidence_id} is not a "
                    f"known claim evidence id")
    if bad:
        return _bad("relation_proposals", "; ".join(reasons), bad)
    return _ok("relation_proposals",
               "all proposals PROPOSED/executed=False with known "
               "endpoints")


def _check_references(references: Iterable[Any],
                      registry: Iterable[Any] = ()) -> GateCheck:
    if not isinstance(references, (tuple, list)) \
            or not isinstance(registry, (tuple, list)):
        return _bad("reference_discipline",
                    "references/registry is not a tuple/list")
    references = tuple(references)
    registry = tuple(registry)
    if not references and not registry:
        return _na("reference_discipline", "no references")
    bad: list[str] = []
    reasons: list[str] = []
    for ref in references:
        evidence_id = getattr(ref, "evidence_id", "?")
        if not isinstance(evidence_id, str):
            evidence_id = "?"
        if getattr(ref, "resolved", False):
            bad.append(evidence_id)
            reasons.append(
                f"{getattr(ref, 'surface', '?')!r} reference "
                f"marked resolved")
        if getattr(ref, "surface", None) not in PRONOUNS:
            bad.append(evidence_id)
            reasons.append(
                f"reference surface "
                f"{getattr(ref, 'surface', None)!r} is not a "
                f"known pronoun/demonstrative")
    for entry in registry:
        if getattr(entry, "resolved", False):
            evidence_id = getattr(entry, "evidence_id", "?")
            bad.append(evidence_id if isinstance(evidence_id, str)
                       else "?")
            reasons.append(
                f"ambiguity entry "
                f"{getattr(entry, 'surface', '?')!r} marked "
                f"resolved")
    if bad:
        return _bad("reference_discipline", "; ".join(reasons), bad)
    return _ok("reference_discipline",
               "references unresolved, candidates retained")


def _held_items_check(unknown_ids: Iterable[str],
                      ambiguous_ids: Iterable[str],
                      reference_ids: Iterable[str]) -> GateCheck:
    unknown_ids = tuple(unknown_ids)
    ambiguous_ids = tuple(ambiguous_ids)
    reference_ids = tuple(reference_ids)
    held = unknown_ids + ambiguous_ids + reference_ids
    if not held:
        return _ok("held_items", "no unknown/ambiguous/unresolved "
                                 "material")
    parts = []
    if unknown_ids:
        parts.append(f"{len(unknown_ids)} unknown")
    if ambiguous_ids:
        parts.append(f"{len(ambiguous_ids)} ambiguous")
    if reference_ids:
        parts.append(f"{len(reference_ids)} unresolved reference")
    return GateCheck(
        "held_items", HOLD,
        "held material blocks admission as settled evidence: "
        + ", ".join(parts), held)


# ---------------------------------------------------------------------------
# Layer 1
# ---------------------------------------------------------------------------

def validate_language_result(text: str,
                             result: HaruLanguageResult) -> GateReport:
    """Re-check a layer-1 result against its source text.

    Recomputes ``analyze(text)`` and requires an exact match
    of claims/unknowns/ambiguous/unresolved references/
    relation proposals (subclass types and kind whitelist
    included).  Also runs the independent checker
    (``haru_independent``), a separate cue grammar that does
    not import the language/structure layers, so a shared
    blind spot cannot PASS by common-cause agreement.
    Claimless text is HOLD ("no claims"), never
    PASS.  Malformed objects FAIL, never raise.
    """
    if not isinstance(text, str) \
            or not isinstance(result, HaruLanguageResult):
        return _report([
            _bad("recomputation",
                 "text/result malformed: expected str + "
                 "HaruLanguageResult"),
            _bad("language_contracts", "malformed language result"),
        ])
    checks: list[GateCheck] = []
    mismatches = _language_mismatches(text, result)
    if mismatches:
        checks.append(_bad(
            "recomputation",
            "result does not exactly recompute from analyze(text): "
            + "; ".join(mismatches[:12])))
    else:
        checks.append(_ok(
            "recomputation",
            "claims/unknowns/ambiguous/references/proposals "
            "exactly recompute from analyze(text)"))
    claims = _as_tuple(result.claims)
    if claims:
        checks.append(_ok("claim_presence",
                          f"{len(claims)} claim(s) present"))
    else:
        checks.append(GateCheck(
            "claim_presence", HOLD,
            "no claims: claimless text (empty / whitespace / "
            "punctuation-only) is held, never admitted as "
            "settled evidence"))
    items = _span_bearing(result)
    checks.append(_check_spans(text, items))
    checks.append(_check_evidence(text, items))

    contract_bad: list[str] = []
    reasons: list[str] = []
    if result.source_text != text:
        reasons.append("result.source_text != supplied text")
    if result.language_id != HARU_LANGUAGE_ID:
        reasons.append(
            f"language_id {result.language_id!r} != "
            f"{HARU_LANGUAGE_ID!r}")
    if _as_tuple(result.discovered_rules):
        reasons.append("discovered_rules is not empty")
    if result.hypothesis_accepted:
        reasons.append("hypothesis_accepted is True at language layer")
    if result.causal_claim:
        reasons.append("causal_claim is True at language layer")
    if getattr(result, "epistemic_probability", None) is not None:
        reasons.append("epistemic_probability is set on result")
    unknown_claim_ids = {
        c.evidence_id for c in claims
        if getattr(c, "kind", None) == "unknown"
        and isinstance(getattr(c, "evidence_id", None), str)}
    unknown_ids = {
        u.evidence_id for u in _as_tuple(result.unknowns)
        if isinstance(getattr(u, "evidence_id", None), str)}
    if unknown_claim_ids != unknown_ids:
        contract_bad.extend(sorted(unknown_claim_ids ^ unknown_ids))
        reasons.append("unknowns tuple does not match unknown claims")
    if reasons:
        checks.append(_bad("language_contracts", "; ".join(reasons),
                           contract_bad))
    else:
        checks.append(_ok(
            "language_contracts",
            "language_id, discovered_rules=[], "
            "hypothesis_accepted=False, causal_claim=False"))

    checks.extend(_check_claims(claims))
    # Independent checker: a separate implementation that does
    # not import the language/structure layers, so a shared
    # cue-grammar blind spot (producer and recomputation
    # agreeing on a wrong asserted claim) still FAILs here
    # instead of PASSing by common-cause agreement.  Its
    # sub-checks are aggregated into one gate check; FAIL /
    # HOLD / UNVERIFIED all block PASS exactly as elsewhere.
    independent = validate_independent(text, result)
    blocking = [c for c in independent.checks
                if c.status in (FAIL, HOLD, UNVERIFIED)]
    checks.append(GateCheck(
        "independent_checker", independent.decision,
        "; ".join(f"{c.name}: {c.reason}" for c in blocking)
        or "independent checker (separate cue grammar, no "
           "language/structure imports) agrees: no held cue "
           "scopes over a plain claim",
        tuple(eid for c in blocking for eid in c.evidence_ids)))
    known_ids = {c.evidence_id for c in claims
                 if isinstance(getattr(c, "evidence_id", None), str)}
    checks.append(_check_proposals(result.relation_proposals,
                                   known_ids))
    checks.append(_check_references(result.unresolved_references))
    checks.append(_held_items_check(
        sorted(unknown_ids),
        [a.evidence_id for a in _as_tuple(result.ambiguous)
         if isinstance(getattr(a, "evidence_id", None), str)],
        [r.evidence_id
         for r in _as_tuple(result.unresolved_references)
         if isinstance(getattr(r, "evidence_id", None), str)]))
    return _report(checks)


# ---------------------------------------------------------------------------
# Layer 2
# ---------------------------------------------------------------------------

def _expected_duplicate_groups(
        claims: Iterable[Claim]) -> dict[tuple, tuple[str, ...]]:
    groups: dict[tuple, list[str]] = {}
    for claim in claims:
        try:
            if claim.subject is None \
                    or predicate_core(claim) is None:
                continue
            key = normalized_claim_key(claim)
        except Exception:
            continue
        groups.setdefault(key, []).append(claim.evidence_id)
    return {key: tuple(ids) for key, ids in groups.items()
            if len(ids) > 1}


def validate_structure(
        structure: HaruStructure,
        language_result: Optional[HaruLanguageResult] = None,
        text: Optional[str] = None,
) -> GateReport:
    """Re-check a layer-2 structure.

    Recomputes ``organize`` from the language result (itself
    recomputed from its source text) or from supplied
    ``text`` and requires an exact match.  With neither a
    language result nor text supplied, recomputation is
    UNVERIFIED: an empty/fabricated structure never PASSes
    on its own say-so.
    """
    if not isinstance(structure, HaruStructure):
        return _report([_bad(
            "structure_recomputation",
            "structure is not a HaruStructure")])
    source = structure.source_text \
        if isinstance(structure.source_text, str) else ""
    checks: list[GateCheck] = []

    # Recomputation (exact organize match).
    if language_result is not None:
        if isinstance(language_result, HaruLanguageResult) \
                and isinstance(language_result.source_text, str):
            mismatches = _language_mismatches(
                language_result.source_text, language_result)
            expected = organize(
                analyze(language_result.source_text))
            mismatches += _structure_mismatches(structure, expected)
            if text is not None \
                    and text != language_result.source_text:
                mismatches.append(
                    "supplied text != language result source_text")
        else:
            mismatches = ["language result malformed"]
        if mismatches:
            checks.append(_bad(
                "structure_recomputation",
                "structure does not exactly recompute from "
                "organize(analyze(text)): "
                + "; ".join(mismatches[:12])))
        else:
            checks.append(_ok(
                "structure_recomputation",
                "structure exactly recomputes from the language "
                "result"))
    elif text is not None:
        if not isinstance(text, str):
            checks.append(_bad("structure_recomputation",
                               "supplied text is not a string"))
        else:
            mismatches = _structure_mismatches(
                structure, organize(analyze(text)))
            if mismatches:
                checks.append(_bad(
                    "structure_recomputation",
                    "structure does not exactly recompute from "
                    "organize(analyze(text)): "
                    + "; ".join(mismatches[:12])))
            else:
                checks.append(_ok(
                    "structure_recomputation",
                    "structure exactly recomputes from supplied "
                    "text"))
    else:
        checks.append(_unverified(
            "structure_recomputation",
            "language result/text not supplied; structure "
            "recomputation not run and never PASS on the "
            "structure alone"))

    claims = _as_tuple(structure.claims)
    references = _as_tuple(structure.references)
    registry = _as_tuple(structure.ambiguity_registry)
    entities = _as_tuple(structure.entities)
    items: list[Any] = [*claims, *references]
    checks.append(_check_spans(source, items))
    checks.append(_check_evidence(source, items))
    checks.extend(_check_claims(claims))
    known_ids = {c.evidence_id for c in claims
                 if isinstance(getattr(c, "evidence_id", None), str)}
    checks.append(_check_proposals(structure.relations, known_ids))
    checks.append(_check_references(references, registry))

    # claims_by_kind must be an exact regrouping of claims.
    regrouped: dict[str, list[str]] = {}
    for claim in claims:
        kind = getattr(claim, "kind", None)
        evidence_id = getattr(claim, "evidence_id", None)
        if isinstance(kind, str) and isinstance(evidence_id, str):
            regrouped.setdefault(kind, []).append(evidence_id)
    by_kind = structure.claims_by_kind \
        if isinstance(structure.claims_by_kind, dict) else {}
    actual = {}
    grouping_malformed = not isinstance(
        structure.claims_by_kind, dict)
    for kind, grouped in by_kind.items():
        if not isinstance(grouped, tuple):
            grouping_malformed = True
            continue
        actual[kind] = [
            c.evidence_id for c in grouped
            if isinstance(getattr(c, "evidence_id", None), str)]
    if grouping_malformed or regrouped != actual:
        checks.append(_bad(
            "structure_grouping",
            "claims_by_kind is not an exact regrouping of claims"))
    else:
        checks.append(_ok("structure_grouping",
                          "claims_by_kind regroups claims exactly"))

    # Entities must come from asserted/negated subject/object.
    entity_bad: list[str] = []
    entity_reasons: list[str] = []
    claim_names = {
        name for claim in claims
        if getattr(claim, "kind", None) in ("asserted", "negated")
        for name in (getattr(claim, "subject", None),
                     getattr(claim, "object", None))
        if isinstance(name, str) and name}
    for entity in entities:
        name = getattr(entity, "name", None)
        evidence_ids = _as_tuple(getattr(entity, "evidence_ids", ()))
        if name not in claim_names:
            entity_bad.extend(
                i for i in evidence_ids if isinstance(i, str))
            entity_reasons.append(
                f"entity {name!r} not an asserted/negated "
                f"subject/object")
        for span in _as_tuple(getattr(entity, "spans", ())):
            start = getattr(span, "start", None)
            end = getattr(span, "end", None)
            if not _is_int(start) or not _is_int(end) \
                    or not (0 <= start <= end <= len(source)) \
                    or source[start:end] != getattr(
                        span, "text", None):
                entity_bad.extend(
                    i for i in evidence_ids
                    if isinstance(i, str))
                entity_reasons.append(
                    f"entity {name!r} span is not an exact "
                    f"source substring")
        for evidence_id in evidence_ids:
            if evidence_id not in known_ids:
                if isinstance(evidence_id, str):
                    entity_bad.append(evidence_id)
                entity_reasons.append(
                    f"entity {name!r} cites unknown evidence "
                    f"{evidence_id!r}")
    if entity_bad or entity_reasons:
        checks.append(_bad("entity_provenance",
                           "; ".join(entity_reasons), entity_bad))
    elif not entities:
        checks.append(_na("entity_provenance", "no entities"))
    else:
        checks.append(_ok("entity_provenance",
                          "entities trace to asserted/negated claims"))

    # Independence: duplicate groups recomputed on the
    # 5-tuple key (subject, content, object, polarity, kind),
    # count must be 1.
    expected_groups = _expected_duplicate_groups(claims)
    actual_groups: dict[tuple, Any] = {}
    dup_bad: list[str] = []
    dup_reasons: list[str] = []
    for group in _as_tuple(structure.duplicate_groups):
        key = (getattr(group, "subject", None),
               getattr(group, "content", None),
               getattr(group, "object", None),
               getattr(group, "polarity", None),
               getattr(group, "kind", None))
        actual_groups[key] = group
        group_ids = [i for i in _as_tuple(
            getattr(group, "evidence_ids", ()))
            if isinstance(i, str)]
        if getattr(group, "independent_count", None) != 1:
            dup_bad.extend(group_ids)
            dup_reasons.append(
                f"duplicate group {key} independent_count="
                f"{getattr(group, 'independent_count', None)!r}, "
                f"must be 1")
        if key not in expected_groups:
            dup_bad.extend(group_ids)
            dup_reasons.append(
                f"duplicate group {key} does not recompute")
        elif set(group_ids) != set(expected_groups[key]):
            dup_bad.extend(group_ids)
            dup_reasons.append(
                f"duplicate group {key} evidence ids do not match "
                f"recomputed group")
    for key, ids in expected_groups.items():
        if key not in actual_groups:
            dup_bad.extend(ids)
            dup_reasons.append(
                f"duplicate group {key} missing; duplicates could "
                f"be miscounted as independent")
    if dup_bad or dup_reasons:
        checks.append(_bad("independence_accounting",
                           "; ".join(dup_reasons), dup_bad))
    elif not expected_groups:
        checks.append(_na("independence_accounting",
                          "no duplicate claims"))
    else:
        checks.append(_ok(
            "independence_accounting",
            "duplicate groups recompute (subject/content/object/"
            "polarity/kind) with independent_count=1"))

    # Unknowns / ambiguity preservation.
    registry_ids = {
        (getattr(e, "kind", None), getattr(e, "evidence_id", None))
        for e in registry}
    dropped = set(getattr(structure, "dropped_texts", ()) or ()) \
        if isinstance(getattr(structure, "dropped_texts", ()),
                      (tuple, list, set)) else set()
    preserve_bad: list[str] = []
    preserve_reasons: list[str] = []
    for claim in claims:
        if getattr(claim, "kind", None) == "unknown" and (
                ("unknown", claim.evidence_id) not in registry_ids
                and claim.evidence_id not in dropped):
            preserve_bad.append(claim.evidence_id)
            preserve_reasons.append(
                f"unknown {claim.evidence_id} missing from "
                f"ambiguity registry")
    for ref in references:
        entry = next((e for e in registry
                      if getattr(e, "kind", None)
                      == "unresolved_reference"
                      and getattr(e, "evidence_id", None)
                      == getattr(ref, "evidence_id", None)), None)
        if entry is None and getattr(ref, "evidence_id", None) \
                not in dropped:
            preserve_bad.append(ref.evidence_id)
            preserve_reasons.append(
                f"reference {getattr(ref, 'surface', '?')!r} "
                f"missing from registry")
        elif entry is not None \
                and _as_tuple(getattr(entry, "candidates", ())) \
                != _as_tuple(getattr(ref, "candidates", ())):
            preserve_bad.append(ref.evidence_id)
            preserve_reasons.append(
                f"reference {getattr(ref, 'surface', '?')!r} "
                f"candidates were dropped or altered in registry")
    if language_result is not None \
            and isinstance(language_result, HaruLanguageResult):
        if language_result.source_text != source:
            preserve_reasons.append(
                "language result source differs from structure source")
        if [getattr(c, "evidence_id", None)
                for c in _as_tuple(language_result.claims)] != \
                [getattr(c, "evidence_id", None) for c in claims]:
            preserve_reasons.append(
                "structure claims do not match language claims")
        for amb in _as_tuple(language_result.ambiguous):
            if ("ambiguous_interpretation", amb.evidence_id) \
                    not in registry_ids \
                    and amb.evidence_id not in dropped:
                preserve_bad.append(amb.evidence_id)
                preserve_reasons.append(
                    f"ambiguous interpretation {amb.evidence_id} "
                    f"missing from registry")
        for unknown in _as_tuple(language_result.unknowns):
            if ("unknown", unknown.evidence_id) not in registry_ids \
                    and unknown.evidence_id not in dropped:
                preserve_bad.append(unknown.evidence_id)
                preserve_reasons.append(
                    f"unknown {unknown.evidence_id} dropped between "
                    f"language and structure layers")
        contract_reasons = []
        if _as_tuple(language_result.discovered_rules):
            contract_reasons.append("discovered_rules not empty")
        if language_result.hypothesis_accepted:
            contract_reasons.append("hypothesis_accepted True")
        if language_result.causal_claim:
            contract_reasons.append("causal_claim True")
        if contract_reasons:
            checks.append(_bad("language_contracts",
                               "; ".join(contract_reasons)))
        else:
            checks.append(_ok("language_contracts",
                              "language contract fields intact"))
    else:
        checks.append(_na(
            "language_contracts",
            "language result not supplied; contract fields not "
            "carried by structure layer"))
    if preserve_bad or preserve_reasons:
        checks.append(_bad("unknowns_preserved",
                           "; ".join(preserve_reasons), preserve_bad))
    else:
        checks.append(_ok(
            "unknowns_preserved",
            "unknowns/ambiguity/references retained in registry"))

    # Contradiction inside one observation: held, not admitted
    # as settled.  (Cross-observation contradiction records are
    # checked in validate_context / validate_memory.)
    try:
        pseudo = HaruLanguageResult(
            language_id=HARU_LANGUAGE_ID, source_text=source,
            claims=claims)
        integrated = tuple(
            IntegratedClaim(
                claim=claim, source_text=source,
                time_words=effective_time_words(pseudo, claim))
            for claim in claims)
        contradictions = detect_contradictions(integrated)
    except Exception as exc:  # malformed claims: FAIL, not raise
        contradictions = ()
        checks.append(_bad(
            "contradiction_honesty",
            f"contradiction recomputation failed on malformed "
            f"claims: {exc}"))
    else:
        if contradictions:
            ids = [eid for c in contradictions
                   for eid in (*c.positive_evidence_ids,
                               *c.negative_evidence_ids)]
            checks.append(GateCheck(
                "contradiction_honesty", HOLD,
                "asserted vs negated same subject/content/object "
                "inside one observation; held ambiguous, not "
                "admitted as settled", tuple(ids)))
        else:
            checks.append(_ok("contradiction_honesty",
                              "no intra-observation contradiction"))

    checks.append(_held_items_check(
        [c.evidence_id for c in claims
         if getattr(c, "kind", None) == "unknown"
         and isinstance(getattr(c, "evidence_id", None), str)],
        [e.evidence_id for e in registry
         if getattr(e, "kind", None) == "ambiguous_interpretation"
         and isinstance(getattr(e, "evidence_id", None), str)],
        [r.evidence_id for r in references
         if isinstance(getattr(r, "evidence_id", None), str)]))
    return _report(checks)


# ---------------------------------------------------------------------------
# Layer 3: context
# ---------------------------------------------------------------------------

def _contradiction_key(c: Any) -> tuple:
    return (c.subject, c.content, getattr(c, "object", None),
            tuple(sorted(c.positive_evidence_ids)),
            tuple(sorted(c.negative_evidence_ids)),
            c.status, c.resolved)


def _context_signature(context: HaruContext) -> tuple:
    return (
        frozenset(context.entity_names),
        Counter(normalized_claim_key(ic.claim)
                for ic in context.integrated_claims),
        Counter(ic.claim.evidence_id
                for ic in context.integrated_claims),
        frozenset(_contradiction_key(c)
                  for c in context.contradictions),
    )


def _permutations(texts: list[str]) -> list[list[str]]:
    """Orderings for the invariance spot-check, hard-capped.

    Exhaustive (duplicates included) up to four texts, as
    before.  Above that, the capped deterministic sample from
    ``haru_context.sampled_permutations`` (at most 12 distinct
    orderings).  The previous rotations-plus-shuffles scheme
    returned O(n) orderings, each re-integrated and
    signatured at O(n), making ``validate_context``
    quadratic; a sampled spot-check must not grow with n.
    """
    if len(texts) <= 4:
        return [list(p) for p in itertools.permutations(texts)]
    return [list(p) for p in sampled_permutations(texts)]


def validate_context(context: HaruContext,
                     texts: Optional[list[str]] = None) -> GateReport:
    """Re-check integrated context, contradiction records, order."""
    if not isinstance(context, HaruContext):
        return _report([_bad("structure_integrity",
                             "context is not a HaruContext")])
    checks: list[GateCheck] = []

    # Per-structure integrity (FAIL propagates; HOLD material
    # is legitimately held inside a context; each structure is
    # recomputed from its own source text).
    sub_failures: list[str] = []
    sub_ids: list[str] = []
    for structure in _as_tuple(context.structures):
        if isinstance(structure, HaruStructure) \
                and isinstance(structure.source_text, str):
            sub = validate_structure(
                structure, analyze(structure.source_text))
        else:
            sub = validate_structure(structure)  # type: ignore[arg-type]
        for check in sub.checks:
            if check.status == FAIL:
                sub_failures.append(f"{check.name}: {check.reason}")
                sub_ids.extend(check.evidence_ids)
    if sub_failures:
        checks.append(_bad("structure_integrity",
                           "; ".join(sub_failures), sub_ids))
    else:
        checks.append(_ok("structure_integrity",
                          "every integrated structure recomputes "
                          "and passes gate invariant checks"))

    # Integrated claims: spans/evidence against their own source.
    span_bad: list[str] = []
    span_reasons: list[str] = []
    integrated_claims = _as_tuple(context.integrated_claims)
    for ic in integrated_claims:
        claim = getattr(ic, "claim", None)
        source_text = getattr(ic, "source_text", None)
        span = getattr(claim, "span", None)
        start = getattr(span, "start", None)
        end = getattr(span, "end", None)
        evidence_id = getattr(claim, "evidence_id", "?")
        if not isinstance(evidence_id, str):
            evidence_id = "?"
        if not isinstance(source_text, str) \
                or not _is_int(start) or not _is_int(end) \
                or not (0 <= start <= end <= len(source_text)) \
                or source_text[start:end] != getattr(
                    span, "text", None):
            span_bad.append(evidence_id)
            span_reasons.append(
                f"{evidence_id}: span mismatch in context")
        elif evidence_id != evidence_id_for(
                source_text, start, end):
            span_bad.append(evidence_id)
            span_reasons.append(
                f"{evidence_id}: evidence id does not "
                f"recompute in context")
    if span_bad:
        checks.append(_bad("span_integrity",
                           "; ".join(span_reasons), span_bad))
    else:
        checks.append(_ok("span_integrity",
                          "integrated claim spans/evidence recompute"))
    checks.extend(_check_claims(
        [ic.claim for ic in integrated_claims
         if hasattr(ic, "claim")]))

    # Contradiction honesty: expected records must exist, held.
    try:
        expected = detect_contradictions(integrated_claims)
        expected_keys = {_contradiction_key(c) for c in expected}
        actual_keys = {_contradiction_key(c)
                       for c in _as_tuple(context.contradictions)}
    except Exception as exc:
        checks.append(_bad(
            "contradiction_honesty",
            f"contradiction recomputation failed on malformed "
            f"context: {exc}"))
    else:
        if expected_keys != actual_keys:
            ids = [eid for c in expected
                   for eid in (*c.positive_evidence_ids,
                               *c.negative_evidence_ids)]
            checks.append(_bad(
                "contradiction_honesty",
                "contradiction records do not match recomputed "
                f"contradictions (expected {len(expected)}, "
                f"recorded {len(_as_tuple(context.contradictions))}); "
                f"silently missing or altered records are a "
                f"failure", ids))
        elif expected:
            checks.append(_ok(
                "contradiction_honesty",
                f"{len(expected)} contradiction(s) recorded "
                f"AMBIGUOUS_HELD, none resolved"))
        else:
            checks.append(_ok("contradiction_honesty",
                              "no contradiction present"))

    # Order invariance spot-check.
    if texts is None:
        checks.append(_unverified(
            "order_invariance",
            "source texts not supplied; permutation check not run"))
    elif not isinstance(texts, (list, tuple)) or not all(
            isinstance(t, str) for t in texts):
        checks.append(_bad("order_invariance",
                           "texts must be a list of strings"))
    elif len(texts) <= 1:
        checks.append(_na("order_invariance",
                          "fewer than two texts to permute"))
    else:
        permutations = _permutations(list(texts))
        base = _context_signature(integrate(list(texts)))
        mismatches = 0
        for permuted in permutations:
            if _context_signature(integrate(permuted)) != base:
                mismatches += 1
        try:
            context_matches = _context_signature(context) == base
        except Exception:
            context_matches = False
        if mismatches or not context_matches:
            checks.append(_bad(
                "order_invariance",
                f"checked {len(permutations)} permutations; "
                f"{mismatches} mismatch(es); supplied context "
                f"{'matches' if context_matches else 'does not match'}"
                f" fresh integration"))
        else:
            checks.append(_ok(
                "order_invariance",
                f"checked {len(permutations)} permutations; entity "
                f"set, claim keys, evidence ids and contradiction "
                f"keys invariant"))
    return _report(checks)


# ---------------------------------------------------------------------------
# Layer 3: hypothesis verification
# ---------------------------------------------------------------------------

def _str_tuple(value: Any) -> Optional[tuple[str, ...]]:
    if isinstance(value, tuple) and all(
            isinstance(v, str) for v in value):
        return value
    return None


def _expected_early_status(hypothesis_text: str) -> Optional[str]:
    """Status determined by the hypothesis alone, or None.

    Mirrors ``haru_reason.verify`` early returns: causal and
    multi-claim/held hypotheses are OUT_OF_MODEL; unidentified
    subjects are UNIDENTIFIED.  ``None`` means the status
    depends on the observations.
    """
    if causal_marker_in(hypothesis_text) is not None:
        return "OUT_OF_MODEL"
    hyp_result = analyze(hypothesis_text)
    hyp_claims = [c for c in hyp_result.claims
                  if c.kind in ("asserted", "negated")]
    if not hyp_claims:
        kinds = [c.kind for c in hyp_result.claims]
        if kinds and all(k in ("reported", "conditional",
                               "uncertain") for k in kinds) \
                and not hyp_result.unresolved_references:
            return "OUT_OF_MODEL"
        return "UNIDENTIFIED"
    held_hyp = [c for c in hyp_result.claims
                if c.kind in ("reported", "conditional",
                              "uncertain")]
    if len(hyp_claims) > 1 or held_hyp:
        return "OUT_OF_MODEL"
    if hyp_claims[0].subject is None:
        return "UNIDENTIFIED"
    return None


def validate_verification(
        verdict: HypothesisVerdict,
        observations: Optional[list[ObservationLike]] = None
        ) -> GateReport:
    """Re-check a hypothesis verdict before acceptance is trusted.

    With observations supplied, support/counter/held/unknown/
    time-mismatched evidence is recomputed (object + time +
    kind rules matching ``haru_reason``) and must equal the
    verdict's sets; status and acceptance must be consistent
    (SUPPORTS requires support and no counterevidence;
    accepted requires SUPPORTS, >=2 verified dependency
    roots after near-duplicate strengthening
    (``analyze_independence`` over the observation texts: a
    near-duplicate republication under a different
    ``source_id`` contributes zero verified roots), no
    counterevidence, and no unverified support -- an
    accepted claim resting on unverified independence is
    UNVERIFIED, never PASS).  Causal (``causal_marker_in``;
    origin から as in 東京から来た is not causal) and
    multi-claim hypotheses must be OUT_OF_MODEL.
    """
    checks: list[GateCheck] = []
    if not isinstance(verdict, HypothesisVerdict):
        return _report([_bad(
            "verdict_consistency",
            "verdict is not a HypothesisVerdict")])

    supporting = _str_tuple(verdict.supporting_evidence_ids)
    counter = _str_tuple(verdict.counterevidence_ids)
    held = _str_tuple(verdict.held_evidence_ids)
    unknown_ids = _str_tuple(verdict.unknown_evidence_ids)
    time_mismatched = _str_tuple(
        verdict.time_mismatched_evidence_ids)
    unverified_support = _str_tuple(verdict.unverified_support_ids)
    support_roots = _str_tuple(verdict.support_roots)
    type_reasons: list[str] = []
    for name, value in (
            ("supporting_evidence_ids", supporting),
            ("counterevidence_ids", counter),
            ("held_evidence_ids", held),
            ("unknown_evidence_ids", unknown_ids),
            ("time_mismatched_evidence_ids", time_mismatched),
            ("unverified_support_ids", unverified_support),
            ("support_roots", support_roots)):
        if value is None:
            type_reasons.append(f"{name} is not a tuple of strings")
    if not isinstance(verdict.hypothesis_text, str):
        type_reasons.append("hypothesis_text is not a string")
    if not isinstance(verdict.status, str):
        type_reasons.append("status is not a string")
    if not isinstance(verdict.accepted, bool) \
            or not isinstance(verdict.causal_claim, bool):
        type_reasons.append("accepted/causal_claim is not a bool")
    if not _is_int(verdict.independent_support_count):
        type_reasons.append(
            "independent_support_count is not an int")
    supporting = supporting or ()
    counter = counter or ()
    held = held or ()
    unknown_ids = unknown_ids or ()
    time_mismatched = time_mismatched or ()
    unverified_support = unverified_support or ()
    support_roots = support_roots or ()

    causal_reasons: list[str] = []
    if verdict.causal_claim:
        causal_reasons.append("causal_claim is True")
    early_status = None
    if isinstance(verdict.hypothesis_text, str):
        marker = causal_marker_in(verdict.hypothesis_text)
        early_status = _expected_early_status(
            verdict.hypothesis_text)
        if marker is not None:
            if verdict.accepted or verdict.status == "SUPPORTS":
                causal_reasons.append(
                    f"causal hypothesis (marker {marker!r}) "
                    f"marked SUPPORTS/accepted")
            elif verdict.status != "OUT_OF_MODEL":
                causal_reasons.append(
                    f"causal hypothesis status {verdict.status}, "
                    f"must be OUT_OF_MODEL")
    if causal_reasons:
        checks.append(_bad("causal_discipline",
                           "; ".join(causal_reasons), supporting))
    else:
        checks.append(_ok("causal_discipline",
                          "no causal claim; causal hypotheses out "
                          "of model (origin から is not causal)"))

    status_reasons: list[str] = list(type_reasons)
    if verdict.status not in ("SUPPORTS", "CONTRADICTS",
                              "INSUFFICIENT_EVIDENCE",
                              "UNIDENTIFIED", "OUT_OF_MODEL"):
        status_reasons.append(f"unknown status {verdict.status!r}")
    if verdict.status == "SUPPORTS" and not supporting:
        status_reasons.append(
            "status SUPPORTS without supporting evidence")
    if counter and verdict.status == "SUPPORTS":
        status_reasons.append(
            "counterevidence present but status is SUPPORTS")
    if verdict.status == "CONTRADICTS" and not counter:
        status_reasons.append(
            "status CONTRADICTS without counterevidence")
    if verdict.accepted and verdict.status != "SUPPORTS":
        status_reasons.append("accepted but status is not SUPPORTS")
    if verdict.accepted and counter:
        status_reasons.append("accepted despite counterevidence")
    if verdict.accepted and observations is None and _is_int(
            verdict.independent_support_count) \
            and verdict.independent_support_count < 2:
        # With observations, recomputation decides: verified
        # insufficiency FAILs there, while acceptance resting
        # on unverified independence is UNVERIFIED, never PASS.
        status_reasons.append(
            "accepted with fewer than 2 independent roots")
    if _is_int(verdict.independent_support_count) \
            and len(support_roots) \
            != verdict.independent_support_count:
        status_reasons.append(
            f"support_roots has {len(support_roots)} root(s) but "
            f"independent_support_count="
            f"{verdict.independent_support_count}")
    for name, ids in (("supporting", supporting),
                      ("counter", counter), ("held", held)):
        if len(ids) != len(set(ids)):
            status_reasons.append(
                f"{name} evidence ids contain duplicates")
    if set(supporting) & set(counter):
        status_reasons.append(
            "same evidence id is both supporting and counter")
    if set(supporting) & set(held):
        status_reasons.append(
            "held evidence also counted as supporting")
    if early_status is not None \
            and verdict.status != early_status:
        status_reasons.append(
            f"hypothesis alone determines status "
            f"{early_status} (causal / multi-claim / held / "
            f"unidentified), verdict says {verdict.status}")
    if early_status is not None and (
            supporting or counter or held):
        status_reasons.append(
            f"{early_status} verdict carries evidence ids; "
            f"out-of-model/unidentified hypotheses evaluate no "
            f"evidence")

    # Independence accounting: counted by dependency roots
    # (source / derivation), never by distinct texts alone.
    independence_reasons: list[str] = []
    unverified_independence = False
    if observations is not None:
        try:
            obs = [as_observation(o) for o in observations]
            expected = verify(verdict.hypothesis_text, obs) \
                if isinstance(verdict.hypothesis_text, str) \
                else None
        except Exception as exc:
            obs = []
            expected = None
            status_reasons.append(
                f"observations malformed; evidence recomputation "
                f"failed: {exc}")
        if expected is not None:
            # Evidence recomputation: exact set equality.
            evidence_reasons: list[str] = []
            for name, actual_ids, expected_ids in (
                    ("supporting", supporting,
                     expected.supporting_evidence_ids),
                    ("counterevidence", counter,
                     expected.counterevidence_ids),
                    ("held", held, expected.held_evidence_ids),
                    ("unknown", unknown_ids,
                     expected.unknown_evidence_ids),
                    ("time-mismatched", time_mismatched,
                     expected.time_mismatched_evidence_ids),
                    ("unverified support", unverified_support,
                     expected.unverified_support_ids)):
                if set(actual_ids) != set(expected_ids):
                    evidence_reasons.append(
                        f"{name} evidence ids "
                        f"{sorted(actual_ids)} != recomputed "
                        f"{sorted(expected_ids)}")
            if verdict.status != expected.status:
                evidence_reasons.append(
                    f"status {verdict.status} != recomputed "
                    f"{expected.status}")
            if verdict.causal_claim != expected.causal_claim:
                evidence_reasons.append(
                    "causal_claim != recomputed "
                    f"{expected.causal_claim}")
            accepted_mismatch = \
                verdict.accepted != expected.accepted
            # Accepted resting on unverified independence is
            # UNVERIFIED (independence unknown, never assumed),
            # not PASS; every other acceptance mismatch is a
            # deterministic inconsistency and FAILs.
            unverified_acceptance = (
                accepted_mismatch and verdict.accepted
                and not expected.accepted
                and expected.status == "SUPPORTS"
                and not expected.counterevidence_ids
                and bool(expected.unverified_support_ids)
                and not evidence_reasons)
            if accepted_mismatch and not unverified_acceptance:
                evidence_reasons.append(
                    f"accepted={verdict.accepted} != recomputed "
                    f"accepted={expected.accepted} "
                    f"({expected.acceptance_reason})")
            if evidence_reasons:
                checks.append(_bad(
                    "evidence_recomputation",
                    "; ".join(evidence_reasons),
                    supporting + counter))
            else:
                checks.append(_ok(
                    "evidence_recomputation",
                    "support/counter/held/unknown/time-mismatched "
                    "sets and status recompute from observations "
                    "(object + time + kind matching)"))

            # Independence recomputed directly from supporting
            # observation instances (per-instance identity:
            # identical text from X, republication by Y derived
            # from X, and independent Z span roots {X, Z}).
            support_claim_ids = set(
                expected.supporting_evidence_ids)
            support_record_ids: list[str] = []
            for observation in obs:
                claim_ids = {
                    c.evidence_id
                    for c in analyze(observation.text).claims}
                if claim_ids & support_claim_ids:
                    record_id = evidence_id_for(
                        observation.text, 0,
                        len(observation.text))
                    if record_id not in support_record_ids:
                        support_record_ids.append(record_id)
            # Same strengthening as haru_reason.verify,
            # recomputed here from texts + provenance (not
            # trusted from the verdict): near-duplicate
            # republication under a fresh source_id yields
            # zero verified roots for that cluster and is
            # unverified independence, never PASS.
            records = [
                IndependenceRecord(
                    record_id=evidence_id_for(
                        o.text, 0, len(o.text)),
                    text=o.text, provenance=o.provenance)
                for o in obs]
            analysis = analyze_independence(
                records,
                selected_record_ids=support_record_ids)
            actual_roots = analysis.verified_roots
            if analysis.unverified_record_ids:
                unverified_independence = True
            if verdict.independent_support_count \
                    != len(actual_roots):
                independence_reasons.append(
                    f"independent_support_count="
                    f"{verdict.independent_support_count} != "
                    f"verified dependency roots "
                    f"{sorted(actual_roots)}; same-source and "
                    f"derived records count once, unspecified "
                    f"provenance counts zero, near-duplicate "
                    f"republication under a different source_id "
                    f"counts zero verified roots")
            if set(support_roots) != set(actual_roots):
                independence_reasons.append(
                    f"support_roots {sorted(support_roots)} != "
                    f"recomputed verified roots "
                    f"{sorted(actual_roots)}")
            if verdict.accepted and len(actual_roots) < 2 \
                    and not unverified_independence:
                independence_reasons.append(
                    "accepted on fewer than 2 verified "
                    "independent roots (same-source / derived "
                    "support counts once)")
            if verdict.accepted and expected.counterevidence_ids:
                independence_reasons.append(
                    "accepted despite recomputed counterevidence")
        else:
            checks.append(_bad(
                "evidence_recomputation",
                "evidence recomputation could not run"))
            independence_reasons.append(
                "independence recomputation could not run")
    else:
        checks.append(_na(
            "evidence_recomputation",
            "observations not supplied; evidence sets not "
            "recomputed (internal consistency only)"))
        if _is_int(verdict.independent_support_count) \
                and verdict.independent_support_count \
                > len(set(supporting)) \
                and not support_roots:
            independence_reasons.append(
                f"independent_support_count="
                f"{verdict.independent_support_count} exceeds "
                f"distinct supporting evidence ids "
                f"({len(set(supporting))})")

    if status_reasons:
        checks.append(_bad("verdict_consistency",
                           "; ".join(status_reasons),
                           supporting + counter))
    else:
        checks.append(_ok("verdict_consistency",
                          "status/acceptance/counterevidence "
                          "consistent"))

    if independence_reasons:
        checks.append(_bad("independence_accounting",
                           "; ".join(independence_reasons),
                           supporting))
    elif observations is not None and unverified_independence \
            and supporting:
        checks.append(_unverified(
            "independence_accounting",
            "supporting provenance unspecified, externally/"
            "ambiguously derived, or near-duplicate under "
            "different source_ids (possible republication); "
            "independence unverified, never assumed "
            "(accepted claims never PASS on unverified "
            "roots)"))
    elif observations is None and verdict.accepted:
        checks.append(_unverified(
            "independence_accounting",
            "observations not supplied; dependency-root "
            "independence of accepted support not checked"))
    elif not supporting:
        checks.append(_na("independence_accounting",
                          "no supporting evidence"))
    else:
        checks.append(_ok(
            "independence_accounting",
            "independent support recomputed as verified "
            "dependency roots after near-duplicate "
            "strengthening; same-source/derived count once"))
    return _report(checks)


# ---------------------------------------------------------------------------
# Layer 4: memory + admission
# ---------------------------------------------------------------------------

def validate_memory(memory: Any) -> GateReport:
    """Re-check stored records, duplicates, contradiction view.

    Every record text is re-analyzed and its claims, time
    words, duplicate flag, and supersedes state recomputed;
    each record must also pass the admission gate (held or
    claimless material smuggled into memory FAILs).  Empty
    memory PASSes with honest counts: record/provenance
    checks are NA (excluded from the applicable base) and
    the contradiction check PASSes on the empty live view --
    PASS there means "no record violates a contract", not
    that any evidence exists.
    """
    checks: list[GateCheck] = []
    records = getattr(memory, "records", None)
    if not isinstance(records, (tuple, list)):
        return _report([_bad("memory_records",
                             "memory.records is not a tuple/list")])
    records = tuple(records)
    bad: list[str] = []
    reasons: list[str] = []
    seen_record_ids: set[str] = set()
    superseded_targets: set[str] = set()
    prior_records: list[Any] = []
    # Indexes over prior records, updated as each record is
    # processed, so per-record recomputation does not rescan
    # all prior history (which made validation quadratic):
    # by record_id for supersedes targets, by evidence_id for
    # duplicate candidates, by superseded target for the
    # records that affect candidate liveness, and prior-id
    # sets handed to the admission gate as-is.
    prior_by_record_id: dict[str, Any] = {}
    prior_by_evidence: dict[str, list[tuple[int, Any]]] = {}
    prior_superseding: dict[str, list[tuple[int, Any]]] = {}
    prior_evidence_set: set[str] = set()
    prior_record_set: set[str] = set()

    def index_prior(index: int, record: Any) -> None:
        prior_records.append(record)
        record_id = getattr(record, "record_id", None)
        if isinstance(record_id, str):
            prior_by_record_id.setdefault(record_id, record)
            prior_record_set.add(record_id)
        evidence_id = getattr(record, "evidence_id", None)
        if isinstance(evidence_id, str):
            prior_by_evidence.setdefault(
                evidence_id, []).append((index, record))
            prior_evidence_set.add(evidence_id)
        supersedes = getattr(record, "supersedes", None)
        if isinstance(supersedes, str):
            prior_superseding.setdefault(
                supersedes, []).append((index, record))
    for index, record in enumerate(records):
        evidence_id = getattr(record, "evidence_id", None)
        label = evidence_id if isinstance(evidence_id, str) else "?"
        sequence = getattr(record, "sequence", None)
        source_text = getattr(record, "source_text", None)
        claims = getattr(record, "claims", None)
        time_words = getattr(record, "time_words", None)
        supersedes = getattr(record, "supersedes", None)
        duplicate_of = getattr(record, "duplicate_of", None)
        provenance = getattr(record, "provenance", None)
        record_id = getattr(record, "record_id", None)
        if not _is_int(sequence) or sequence != index:
            bad.append(label)
            reasons.append(
                f"record sequence {sequence!r} != {index}")
        if not isinstance(source_text, str):
            bad.append(label)
            reasons.append("record source_text is not a string")
            index_prior(index, record)
            continue
        expected_evidence = evidence_id_for(
            source_text, 0, len(source_text))
        if evidence_id != expected_evidence:
            bad.append(label)
            reasons.append(
                f"record evidence id {evidence_id!r} != "
                f"recomputed {expected_evidence}")
        expected_record_id = f"{expected_evidence}#{index}"
        if record_id != expected_record_id:
            bad.append(label)
            reasons.append(
                f"record_id {record_id!r} != recomputed "
                f"{expected_record_id}")
        if expected_record_id in seen_record_ids:
            bad.append(label)
            reasons.append(
                f"duplicate record_id {expected_record_id}")
        # Claims / time words recompute from the record text.
        result = analyze(source_text)
        if not result.claims:
            bad.append(label)
            reasons.append(
                "claimless record in memory (no claims); it "
                "could never have passed admission")
        claim_mismatches = _exact_mismatches(
            claims, result.claims, "claims") \
            if isinstance(claims, tuple) else \
            ["claims is not a tuple"]
        if claim_mismatches:
            bad.append(label)
            reasons.append(
                "stored claims do not recompute: "
                + "; ".join(claim_mismatches[:6]))
        expected_times = tuple(
            effective_time_words(result, claim)
            for claim in result.claims)
        if time_words != expected_times or not isinstance(
                time_words, tuple):
            bad.append(label)
            reasons.append(
                f"stored time_words {time_words!r} != "
                f"recomputed {expected_times!r}")
        # Supersedes state: earlier, non-duplicate, not
        # already superseded (no branching), and a same-text
        # duplicate correction must not vanish the evidence.
        if supersedes is not None:
            if not isinstance(supersedes, str) \
                    or supersedes not in seen_record_ids:
                bad.append(label)
                reasons.append(
                    f"supersedes target {supersedes!r} is not "
                    f"an earlier record_id (record identity, "
                    f"not evidence identity)")
            elif supersedes not in prior_by_record_id:
                # seen as an expected id but no prior record
                # actually carries it (tampered record_id):
                # FAIL, never raise on tampered objects.
                bad.append(label)
                reasons.append(
                    f"supersedes target {supersedes} is not "
                    f"carried by any earlier record")
                superseded_targets.add(supersedes)
            else:
                target = prior_by_record_id[supersedes]
                if getattr(target, "duplicate_of", None) \
                        is not None:
                    bad.append(label)
                    reasons.append(
                        f"supersedes target {supersedes} is a "
                        f"duplicate record")
                if supersedes in superseded_targets:
                    bad.append(label)
                    reasons.append(
                        f"supersedes target {supersedes} already "
                        f"superseded (branching correction)")
                if duplicate_of is not None \
                        and source_text == getattr(
                            target, "source_text", None):
                    bad.append(label)
                    reasons.append(
                        "same-text duplicate correction "
                        "supersedes the original; evidence "
                        "vanishes from the live view")
                superseded_targets.add(supersedes)
        # Duplicate state recomputes from prior records.
        if isinstance(provenance, Provenance):
            try:
                # Same recomputation over the indexed subset:
                # only same-evidence candidates can be the
                # target and only their superseding records
                # affect liveness (original order preserved).
                candidates = prior_by_evidence.get(
                    expected_evidence, [])
                subset = list(candidates)
                for _, candidate in candidates:
                    candidate_id = getattr(
                        candidate, "record_id", None)
                    if not isinstance(candidate_id, str) \
                            and hasattr(candidate, "sequence"):
                        # expected_duplicate_of's fallback id.
                        candidate_id = (
                            f"{expected_evidence}"
                            f"#{candidate.sequence}")
                    if isinstance(candidate_id, str):
                        subset.extend(prior_superseding.get(
                            candidate_id, []))
                subset_records = [
                    r for _, r in sorted(
                        {i: r for i, r in subset}.items())]
                expected_duplicate = expected_duplicate_of(
                    subset_records, expected_evidence, provenance)
            except Exception as exc:
                expected_duplicate = None
                bad.append(label)
                reasons.append(
                    f"duplicate recomputation failed: {exc}")
            if duplicate_of != expected_duplicate:
                bad.append(label)
                reasons.append(
                    f"duplicate_of {duplicate_of!r} != "
                    f"recomputed {expected_duplicate!r}")
        else:
            bad.append(label)
            reasons.append("record provenance is not a Provenance")
        seen_record_ids.add(expected_record_id)
        # The record must pass the admission gate against the
        # records before it (held/claimless/contradictory or
        # self-derived material smuggled in FAILs).
        if isinstance(provenance, Provenance):
            gate_report = gate_observation(
                source_text, result=result,
                structure=organize(result),
                provenance=provenance,
                prior_evidence_ids=prior_evidence_set,
                prior_record_ids=prior_record_set,
                own_record_id=expected_record_id)
            if gate_report.decision != PASS:
                bad.append(label)
                reasons.append(
                    f"record would not pass admission gate: "
                    f"{gate_report.decision} ("
                    + "; ".join(
                        f"{c.name}: {c.reason}"
                        for c in gate_report.checks
                        if c.status in (FAIL, HOLD)) + ")")
        index_prior(index, record)
    if bad or reasons:
        checks.append(_bad("memory_records", "; ".join(reasons), bad))
    elif not records:
        checks.append(_na("memory_records", "memory is empty"))
    else:
        checks.append(_ok(
            "memory_records",
            "sequences, record ids, whole-text evidence ids, "
            "claims/time_words recomputed from record texts, "
            "duplicate/supersedes state recomputed, every "
            "record passes the admission gate"))

    # Provenance discipline per record + root summary.
    prov_bad: list[str] = []
    prov_reasons: list[str] = []
    prior_evidence_ids: set[str] = set()
    prior_record_ids: set[str] = set()
    for index, record in enumerate(records):
        provenance = getattr(record, "provenance", None)
        evidence_id = getattr(record, "evidence_id", None)
        record_id = getattr(record, "record_id", None)
        check = validate_provenance(
            provenance,
            own_evidence_id=evidence_id
            if isinstance(evidence_id, str) else None,
            prior_evidence_ids=prior_evidence_ids,
            own_record_id=record_id
            if isinstance(record_id, str) else None,
            prior_record_ids=prior_record_ids)
        if check.status == FAIL:
            if isinstance(evidence_id, str):
                prov_bad.append(evidence_id)
            prov_reasons.append(check.reason)
        if isinstance(evidence_id, str):
            prior_evidence_ids.add(evidence_id)
        if isinstance(record_id, str):
            prior_record_ids.add(record_id)
    if prov_bad or prov_reasons:
        checks.append(_bad("provenance", "; ".join(prov_reasons),
                           prov_bad))
    elif not records:
        checks.append(_na("provenance", "memory is empty"))
    else:
        try:
            analysis = record_dependency_roots(records)
            live_ids = [
                r.record_id for r in records
                if getattr(r, "duplicate_of", None) is None
                and r.record_id not in superseded_targets]
            live_analysis = record_dependency_roots(
                records, selected_record_ids=live_ids)
            summary = (
                f"{len(analysis.roots)} dependency root(s) over "
                f"all records, {len(live_analysis.roots)} over "
                f"the live view, "
                f"{len(analysis.unverified_record_ids)} record(s) "
                f"with unverified independence; source_id is "
                f"self-declared")
        except Exception as exc:
            summary = f"root analysis failed: {exc}"
            checks.append(_bad("provenance", summary))
        else:
            checks.append(_ok("provenance", summary))

    # Contradiction view must match recomputation over live view.
    superseded = {r.supersedes for r in records
                  if isinstance(getattr(r, "supersedes", None), str)}
    try:
        integrated = tuple(
            IntegratedClaim(
                claim=claim, source_text=record.source_text,
                time_words=times)
            for record in records
            if getattr(record, "duplicate_of", None) is None
            and getattr(record, "record_id", None) not in superseded
            for claim, times in zip(
                _as_tuple(record.claims),
                _as_tuple(record.time_words)))
        expected = {_contradiction_key(c)
                    for c in detect_contradictions(integrated)}
        actual = {_contradiction_key(c)
                  for c in memory.contradictions()}
    except Exception as exc:
        checks.append(_bad(
            "contradiction_honesty",
            f"contradiction view recomputation failed: {exc}"))
    else:
        if expected != actual:
            checks.append(_bad(
                "contradiction_honesty",
                "memory contradiction view does not match "
                "recomputed live-view contradictions"))
        elif expected:
            checks.append(_ok(
                "contradiction_honesty",
                f"{len(expected)} contradiction(s) recorded held "
                f"in memory view"))
        else:
            checks.append(_ok("contradiction_honesty",
                              "no live-view contradiction"))
    return _report(checks)


def validate_provenance(
        provenance: Provenance,
        own_evidence_id: Optional[str] = None,
        prior_evidence_ids: Iterable[str] = (),
        own_record_id: Optional[str] = None,
        prior_record_ids: Iterable[str] = ()) -> GateCheck:
    """Provenance well-formedness (not source truth).

    ``derived_from`` is record-id based.  A bare evidence id
    naming the record's own whole-text id is legitimate
    republication of identical text only when an earlier
    record carries that id (exactly one earlier record
    resolves it; several make it an unverified placeholder,
    see ``haru_provenance``); with no earlier record it is
    self-derivation and fails.  Deriving from one's own
    ``record_id`` always fails.
    """
    if not isinstance(provenance, Provenance):
        return _bad("provenance",
                    "provenance is not a Provenance instance")
    reasons: list[str] = []
    source_id = provenance.source_id
    if source_id is not None and (
            not isinstance(source_id, str)
            or not source_id
            or source_id != source_id.strip()):
        reasons.append(
            f"source_id {source_id!r} is not a normalized "
            f"non-empty string")
    derived = provenance.derived_from
    if not isinstance(derived, tuple) or not all(
            isinstance(d, str) and d for d in derived):
        reasons.append(
            "derived_from is not a tuple of non-empty strings")
        derived = ()
    if own_record_id is not None and own_record_id in derived:
        reasons.append("record derives from itself (record_id)")
    # Membership only: callers with an index pass a set for
    # O(1) lookup; copying it into a new set here made every
    # admission O(n) in memory size.
    if own_evidence_id is not None \
            and own_evidence_id in derived \
            and own_evidence_id not in prior_evidence_ids:
        reasons.append("record derives from itself")
    if len(set(derived)) != len(derived):
        reasons.append("duplicate derived_from entries")
    if reasons:
        return _bad("provenance", "; ".join(reasons))
    if provenance.source_specified or derived:
        return _ok("provenance",
                   "source/derivation declared; independence "
                   "counted by dependency roots (unresolved "
                   "derived_from is an unverified placeholder, "
                   "never expanded)")
    return _ok("provenance",
               "provenance unspecified; independence unverified, "
               "never assumed")


def gate_observation(
        text: str,
        result: Optional[HaruLanguageResult] = None,
        structure: Optional[HaruStructure] = None,
        provenance: Optional[Provenance] = None,
        prior_evidence_ids: Iterable[str] = (),
        prior_record_ids: Iterable[str] = (),
        own_record_id: Optional[str] = None) -> GateReport:
    """Gate one observation without admitting it anywhere.

    Runs analyze -> organize -> gate unless precomputed (or,
    in adversarial tests, tampered) ``result``/``structure``
    objects are supplied; supplied objects are recomputed
    against the text, so tampering FAILs.
    """
    if not isinstance(text, str):
        return _report([_bad(
            "recomputation", "observation text is not a string")])
    if result is None:
        result = analyze(text)
    if structure is None:
        try:
            structure = organize(result)
        except Exception as exc:
            return _report([
                validate_language_result(text, result).checks[0],
                _bad("structure_recomputation",
                     f"organize failed on supplied result: {exc}"),
            ])
    checks: list[GateCheck] = []
    language_report = validate_language_result(text, result)
    structure_report = validate_structure(structure, result)
    # Merge without double-counting identical check names:
    # language checks first, then structure-only checks.
    seen_names: set[str] = set()
    for check in (*language_report.checks, *structure_report.checks):
        if check.name in seen_names:
            # Keep the worse status for a duplicated name.
            existing = next(c for c in checks
                            if c.name == check.name)
            rank = {FAIL: 3, HOLD: 2, UNVERIFIED: 1, PASS: 0, NA: 0}
            if rank[check.status] > rank[existing.status]:
                checks[checks.index(existing)] = check
            continue
        seen_names.add(check.name)
        checks.append(check)
    if provenance is not None:
        checks.append(validate_provenance(
            provenance,
            own_evidence_id=evidence_id_for(text, 0, len(text)),
            prior_evidence_ids=prior_evidence_ids,
            own_record_id=own_record_id,
            prior_record_ids=prior_record_ids))
    return _report(checks)


def admit_to_memory(
        memory: Any,
        text: str,
        result: Optional[HaruLanguageResult] = None,
        structure: Optional[HaruStructure] = None,
        provenance: Optional[Provenance] = None,
        source_id: Optional[str] = None,
        derived_from: Iterable[str] = (),
        origin_note: Optional[str] = None) -> GateReport:
    """Gate one observation into memory; PASS or unchanged.

    Single gate run: supplied ``result``/``structure`` objects
    are validated by the same gate that admits (no redundant
    re-gate), and the storage analysis is passed through to
    the append.  Memory is modified only on overall PASS.
    Passing both ``provenance=`` and ``source_id`` /
    ``derived_from`` / ``origin_note`` is a ``ValueError``.
    """
    if provenance is not None:
        if not isinstance(provenance, Provenance):
            raise ValueError(
                "provenance must be a Provenance instance")
        if source_id is not None or origin_note is not None \
                or derived_from not in ((), []):
            raise ValueError(
                "pass either provenance= or "
                "source_id/derived_from/origin_note, not both")
    else:
        provenance = Provenance(
            source_id=source_id,
            derived_from=derived_from,
            origin_note=origin_note)
    gated_append = getattr(memory, "_gated_append", None)
    if callable(gated_append):
        try:
            record, report = gated_append(
                text, supersedes=None, provenance=provenance,
                result=result, structure=structure)
        except GateRefusal as refusal:
            return refusal.report
        return replace(report, admitted=True,
                       record_evidence_id=record.evidence_id,
                       record_id=record.record_id)
    # Duck-typed memory without the internal gated append:
    # gate here, then use its public gated add.
    report = gate_observation(
        text, result=result, structure=structure,
        provenance=provenance,
        prior_evidence_ids=[r.evidence_id
                            for r in memory.records],
        prior_record_ids=[r.record_id for r in memory.records])
    if report.decision != PASS:
        return report
    try:
        record = memory.add(text, provenance=provenance)
    except GateRefusal as refusal:
        return refusal.report
    return replace(report, admitted=True,
                   record_evidence_id=record.evidence_id,
                   record_id=record.record_id)
