"""HARU learning / adaptation layer (layer 8): proposals, not edits.

New implementation, started 2026-12-14; see ``docs/haru.md``
for the honest status.  This layer captures failures and turns
them into *improvement proposals* (e.g. a proposed cue addition
to a ``haru_language`` cue table, or a rule-change description).
It deliberately has **no automatic self-modification**:

- A proposal is data.  Creating, evaluating, approving, or even
  "applying" a proposal never mutates the ``haru_language`` cue
  tables (or any other module) at runtime.  ``apply()`` only
  records that a human landed the change, plus a version tag
  naming the human commit/release that contains it.  The actual
  code change is a human commit, reviewed as code; this ledger
  is the audit trail around it, not the mechanism of change.
  ``rollback()`` likewise only records the revert.
- Proposal and application are strictly separated by lifecycle:
  ``PROPOSED -> EVALUATED -> APPROVED / REJECTED -> APPLIED ->
  ROLLED_BACK``.  A proposal cannot be approved before it has
  been evaluated, and cannot be applied before an explicit
  ``approve(approver)`` call.  Approving a proposal whose latest
  evaluation regressed requires an explicit override reason.
  When ``proposed_by`` is recorded, the approver must differ
  from the proposer (no self-approval).
- Evaluation runs a caller-supplied ``regression_fn`` over a
  NON-sealed regression set and records before/after pass/fail
  counts.  This module never touches any sealed held-out set;
  it cannot verify what set the caller used, so the caller must
  name it (``regression_set_id``) and declaring ``sealed=True``
  is refused outright.  Before/after totals must match and be
  non-empty: an evaluation over different-sized (or empty) sets
  is not a comparison and is rejected, leaving the proposal
  unchanged.  The regression function receives a copy of the
  proposal, so it cannot mutate lifecycle state.
- Failures (gate refusals, contradictions, corrections,
  confident-error reports) are captured as immutable
  ``FailureRecord``s with a category classification, source
  text, evidence ids, and a timestamp-free sequence number
  (ordering is by sequence only; no wall clock is read).
- Regression test generation produces a test-case *spec* as
  plain data (input text, expected kind/status).  Specs are
  never executed here; turning one into a running test is a
  human/code-review step, same as applying a proposal.
- The ledger is append-only: failures, proposals, and lifecycle
  events are never deleted or rewritten.  Public accessors
  return copies of proposals, so mutating a returned object
  cannot rewrite ledger state; ledger methods are authoritative.
  ``checkpoint`` / ``restore`` round-trip exactly through JSON,
  and restore validates referential integrity and that each
  proposal's status is backed by its event history (a crafted
  checkpoint claiming APPLIED without an applied event, an
  evaluation, and an approver is refused).  A checkpoint has no
  authenticity or signature, same as ``haru_memory``.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Iterable, Optional

from .haru_gate import GateRefusal, GateReport
from .haru_language import (
    CAUSAL_CONNECTIVES,
    CONDITION_CUES,
    DOUBLE_NEGATION_CUES,
    FICTION_FRAMINGS,
    FIGURATIVE_CUES,
    HEARSAY_CUES,
    IMPERATIVE_CUES,
    MODALITY_CUES,
    NEGATION_CUES,
    PRONOUNS,
    TEMPORAL_CONNECTIVES,
    TIME_WORDS,
    WISH_CUES,
)

__all__ = [
    "CUE_TABLES",
    "Evaluation",
    "FailureCategory",
    "FailureOrigin",
    "FailureRecord",
    "ImprovementProposal",
    "LedgerEvent",
    "LifecycleError",
    "ProposalKind",
    "ProposalLedger",
    "ProposalStatus",
    "classify_failure",
    "evaluate_proposal",
    "generate_regression_test_spec",
]

# Read-only view of the language layer's cue inventories, used
# only to validate that a proposed cue addition names a real
# table and is not already present at proposal time.  Nothing
# here ever writes into these tuples.
CUE_TABLES: dict[str, tuple[str, ...]] = {
    "TIME_WORDS": TIME_WORDS,
    "PRONOUNS": PRONOUNS,
    "HEARSAY_CUES": HEARSAY_CUES,
    "MODALITY_CUES": MODALITY_CUES,
    "WISH_CUES": WISH_CUES,
    "FIGURATIVE_CUES": FIGURATIVE_CUES,
    "FICTION_FRAMINGS": FICTION_FRAMINGS,
    "CONDITION_CUES": CONDITION_CUES,
    "IMPERATIVE_CUES": IMPERATIVE_CUES,
    "NEGATION_CUES": NEGATION_CUES,
    "DOUBLE_NEGATION_CUES": DOUBLE_NEGATION_CUES,
    "CAUSAL_CONNECTIVES": CAUSAL_CONNECTIVES,
    "TEMPORAL_CONNECTIVES": TEMPORAL_CONNECTIVES,
}


class LifecycleError(ValueError):
    """A proposal lifecycle transition that is not allowed."""


class FailureOrigin(str, Enum):
    """Where a captured failure came from."""

    GATE_REFUSAL = "gate_refusal"
    CONTRADICTION = "contradiction"
    CORRECTION = "correction"
    CONFIDENT_ERROR = "confident_error"
    OTHER = "other"


class FailureCategory(str, Enum):
    """What kind of defect a failure points at."""

    CUE_GAP = "cue_gap"            # a surface cue is missing/misfiring
    SCOPE_ERROR = "scope_error"    # negation/condition scope misjudged
    REFERENCE = "reference"        # unresolved/misresolved reference
    PROVENANCE = "provenance"      # source/independence accounting
    CONTRADICTION = "contradiction"
    OTHER = "other"


class ProposalKind(str, Enum):
    CUE_ADDITION = "cue_addition"
    RULE_CHANGE = "rule_change"
    OTHER = "other"


class ProposalStatus(str, Enum):
    PROPOSED = "PROPOSED"
    EVALUATED = "EVALUATED"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    APPLIED = "APPLIED"
    ROLLED_BACK = "ROLLED_BACK"


# ---------------------------------------------------------------------------
# Validation helpers (strict, JSON-shaped data only)
# ---------------------------------------------------------------------------

def _is_int(value: Any) -> bool:
    return type(value) is int


def _require_str(value: Any, field_name: str,
                 allow_empty: bool = False) -> str:
    if not isinstance(value, str) or (not allow_empty
                                      and not value.strip()):
        raise ValueError(
            f"{field_name} must be a "
            f"{'' if allow_empty else 'non-empty '}string")
    return value


def _require_str_tuple(value: Any, field_name: str) -> tuple[str, ...]:
    if isinstance(value, str) or not isinstance(
            value, (list, tuple)):
        raise ValueError(f"{field_name} must be a list of strings")
    out = tuple(value)
    for item in out:
        _require_str(item, field_name)
    if len(set(out)) != len(out):
        raise ValueError(f"{field_name} must not contain duplicates")
    return out


def _require_optional_str(value: Any, field_name: str) -> Optional[str]:
    if value is None:
        return None
    return _require_str(value, field_name)


def _exact_keys(data: Any, allowed: set[str], what: str) -> dict:
    if not isinstance(data, dict):
        raise ValueError(f"{what} must be an object")
    unknown = set(data) - allowed
    missing = allowed - set(data)
    if unknown or missing:
        raise ValueError(
            f"{what}: unknown keys {sorted(unknown)}, "
            f"missing keys {sorted(missing)}")
    return data


def _enum_value(enum_cls: type[Enum], value: Any, field_name: str):
    if isinstance(value, enum_cls):
        return value
    try:
        return enum_cls(value)
    except (ValueError, TypeError):
        raise ValueError(
            f"{field_name} must be one of "
            f"{[e.value for e in enum_cls]}, got {value!r}") from None


# ---------------------------------------------------------------------------
# Failure capture and classification
# ---------------------------------------------------------------------------

# Keyword rules, checked in order: provenance and reference
# defects are more specific than a generic cue miss, and a
# scope error must not be flattened into a cue gap.  Gate check
# names (haru_gate) are matched through the same table.
_CATEGORY_KEYWORDS: tuple[tuple[FailureCategory, tuple[str, ...]], ...] = (
    (FailureCategory.PROVENANCE, (
        "provenance", "independence", "derived_from", "source_id",
        "duplicate", "support_root", "unverified_support",
        "entity_provenance", "出典", "由来", "独立性")),
    (FailureCategory.REFERENCE, (
        "reference", "pronoun", "unresolved", "代名詞", "参照")),
    (FailureCategory.CONTRADICTION, (
        "contradiction", "counterevidence", "矛盾")),
    (FailureCategory.SCOPE_ERROR, (
        "scope", "embedded_negation", "範囲", "スコープ")),
    (FailureCategory.CUE_GAP, (
        "cue", "hearsay", "modality", "wish", "figurative",
        "fiction", "imperative", "negation", "conditional",
        "no_upgrade", "claim_contracts", "伝聞", "推量", "願望",
        "比喩", "キュー")),
)


def classify_failure(origin: FailureOrigin | str,
                     detail: str = "",
                     check_names: Iterable[str] = ()
                     ) -> FailureCategory:
    """Classify a failure from its origin and surface signals.

    Deterministic keyword classification over the detail text
    and (for gate refusals) the names of the checks that did
    not pass.  This is a triage label for proposal generation,
    not a diagnosis: callers who know better pass an explicit
    category when recording.
    """
    origin = _enum_value(FailureOrigin, origin, "origin")
    haystack = (detail + " " + " ".join(check_names)).lower()
    for category, keywords in _CATEGORY_KEYWORDS:
        if any(keyword in haystack for keyword in keywords):
            return category
    if origin is FailureOrigin.CONTRADICTION:
        return FailureCategory.CONTRADICTION
    return FailureCategory.OTHER


@dataclass(frozen=True)
class FailureRecord:
    """One captured failure; immutable once recorded."""

    sequence: int
    origin: FailureOrigin
    category: FailureCategory
    source_text: str
    detail: str = ""
    evidence_ids: tuple[str, ...] = ()
    check_names: tuple[str, ...] = ()
    gate_decision: Optional[str] = None
    expected_kind: Optional[str] = None
    expected_status: Optional[str] = None
    observed: str = ""

    def __post_init__(self) -> None:
        if not _is_int(self.sequence) or self.sequence < 0:
            raise ValueError("sequence must be a non-negative int")
        object.__setattr__(self, "origin", _enum_value(
            FailureOrigin, self.origin, "origin"))
        object.__setattr__(self, "category", _enum_value(
            FailureCategory, self.category, "category"))
        _require_str(self.source_text, "source_text", allow_empty=True)
        _require_str(self.detail, "detail", allow_empty=True)
        _require_str(self.observed, "observed", allow_empty=True)
        object.__setattr__(self, "evidence_ids", _require_str_tuple(
            self.evidence_ids, "evidence_ids"))
        object.__setattr__(self, "check_names", _require_str_tuple(
            self.check_names, "check_names"))
        for name in ("gate_decision", "expected_kind",
                     "expected_status"):
            _require_optional_str(getattr(self, name), name)

    @property
    def failure_id(self) -> str:
        return f"failure:{self.sequence}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "failure_id": self.failure_id,
            "origin": self.origin.value,
            "category": self.category.value,
            "source_text": self.source_text,
            "detail": self.detail,
            "evidence_ids": list(self.evidence_ids),
            "check_names": list(self.check_names),
            "gate_decision": self.gate_decision,
            "expected_kind": self.expected_kind,
            "expected_status": self.expected_status,
            "observed": self.observed,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "FailureRecord":
        _exact_keys(data, {
            "sequence", "failure_id", "origin", "category",
            "source_text", "detail", "evidence_ids", "check_names",
            "gate_decision", "expected_kind", "expected_status",
            "observed"}, "failure record")
        record = cls(
            sequence=data["sequence"], origin=data["origin"],
            category=data["category"],
            source_text=data["source_text"], detail=data["detail"],
            evidence_ids=data["evidence_ids"],
            check_names=data["check_names"],
            gate_decision=data["gate_decision"],
            expected_kind=data["expected_kind"],
            expected_status=data["expected_status"],
            observed=data["observed"])
        if data["failure_id"] != record.failure_id:
            raise ValueError(
                "failure_id does not recompute from sequence")
        return record


def generate_regression_test_spec(failure: FailureRecord) -> dict[str, Any]:
    """A regression test-case spec for ``failure``, as data only.

    The spec is never executed here.  When the failure does not
    carry an expected kind/status, the spec says so
    (``needs_expected``) instead of inventing an expectation.
    """
    if not isinstance(failure, FailureRecord):
        raise ValueError("failure must be a FailureRecord")
    needs_expected = (failure.expected_kind is None
                      and failure.expected_status is None)
    return {
        "spec_id": f"regression:{failure.sequence}",
        "failure_id": failure.failure_id,
        "origin": failure.origin.value,
        "category": failure.category.value,
        "input_text": failure.source_text,
        "expected_kind": failure.expected_kind,
        "expected_status": failure.expected_status,
        "observed": failure.observed,
        "evidence_ids": list(failure.evidence_ids),
        "assertion": ("manual_review" if needs_expected
                      else "kind_status_match"),
        "needs_expected": needs_expected,
        "executable": False,
        "sealed": False,
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Evaluation:
    """Before/after regression counts for one proposal."""

    regression_set_id: str
    before_pass: int
    before_fail: int
    after_pass: int
    after_fail: int

    def __post_init__(self) -> None:
        _require_str(self.regression_set_id, "regression_set_id")
        for name in ("before_pass", "before_fail",
                     "after_pass", "after_fail"):
            value = getattr(self, name)
            if not _is_int(value) or value < 0:
                raise ValueError(f"{name} must be a non-negative int")
        if self.before_total == 0 or self.after_total == 0:
            raise ValueError(
                "evaluation over an empty regression set is "
                "not a comparison")
        if self.before_total != self.after_total:
            raise ValueError(
                "before/after totals differ "
                f"({self.before_total} != {self.after_total}); "
                "the same regression set must be used")

    @property
    def before_total(self) -> int:
        return self.before_pass + self.before_fail

    @property
    def after_total(self) -> int:
        return self.after_pass + self.after_fail

    @property
    def delta_pass(self) -> int:
        return self.after_pass - self.before_pass

    @property
    def delta_fail(self) -> int:
        return self.after_fail - self.before_fail

    @property
    def regressed(self) -> bool:
        return self.after_fail > self.before_fail

    @property
    def improved(self) -> bool:
        return self.after_pass > self.before_pass

    def to_dict(self) -> dict[str, Any]:
        return {
            "regression_set_id": self.regression_set_id,
            "before_pass": self.before_pass,
            "before_fail": self.before_fail,
            "after_pass": self.after_pass,
            "after_fail": self.after_fail,
            "delta_pass": self.delta_pass,
            "delta_fail": self.delta_fail,
            "regressed": self.regressed,
            "improved": self.improved,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "Evaluation":
        _exact_keys(data, {
            "regression_set_id", "before_pass", "before_fail",
            "after_pass", "after_fail", "delta_pass", "delta_fail",
            "regressed", "improved"}, "evaluation")
        evaluation = cls(
            regression_set_id=data["regression_set_id"],
            before_pass=data["before_pass"],
            before_fail=data["before_fail"],
            after_pass=data["after_pass"],
            after_fail=data["after_fail"])
        # Derived fields must recompute; a crafted checkpoint
        # cannot claim "not regressed" over regressing counts.
        for name in ("delta_pass", "delta_fail",
                     "regressed", "improved"):
            if data[name] != getattr(evaluation, name):
                raise ValueError(
                    f"evaluation {name} does not recompute")
        return evaluation


def _parse_counts(raw: Any) -> tuple[int, int, int, int]:
    """Normalize a regression_fn result to four counts.

    Accepted shapes: ``{"before": {"pass": n, "fail": m},
    "after": {...}}`` (``passed``/``failed`` also accepted), or
    ``((before_pass, before_fail), (after_pass, after_fail))``.
    """
    def pair(value: Any, what: str) -> tuple[int, int]:
        if isinstance(value, dict):
            keys = set(value)
            if keys == {"pass", "fail"}:
                return value["pass"], value["fail"]
            if keys == {"passed", "failed"}:
                return value["passed"], value["failed"]
            raise ValueError(
                f"regression {what} counts must have pass/fail keys")
        if isinstance(value, (list, tuple)) and len(value) == 2:
            return value[0], value[1]
        raise ValueError(
            f"regression {what} counts must be a pass/fail pair")

    if isinstance(raw, dict):
        if set(raw) != {"before", "after"}:
            raise ValueError(
                "regression result must have before/after keys")
        before = pair(raw["before"], "before")
        after = pair(raw["after"], "after")
    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
        before = pair(raw[0], "before")
        after = pair(raw[1], "after")
    else:
        raise ValueError(
            "regression_fn must return before/after pass/fail counts")
    return before[0], before[1], after[0], after[1]


# ---------------------------------------------------------------------------
# Improvement proposals and their lifecycle
# ---------------------------------------------------------------------------

@dataclass
class ImprovementProposal:
    """A proposed change, strictly separated from its application.

    Lifecycle transitions are enforced here; the ledger wraps
    them with append-only events.  ``apply``/``rollback`` only
    record the human code change/revert (see module docstring).
    """

    sequence: int
    failure_ids: tuple[str, ...]
    kind: ProposalKind
    description: str
    target: str = ""
    proposed_value: str = ""
    rationale: str = ""
    proposed_by: str = ""
    status: ProposalStatus = ProposalStatus.PROPOSED
    evaluations: tuple[Evaluation, ...] = ()
    approver: str = ""
    approval_override_reason: str = ""
    rejector: str = ""
    rejection_reason: str = ""
    applied_by: str = ""
    version_tag: str = ""
    rolled_back_by: str = ""
    rollback_reason: str = ""

    def __post_init__(self) -> None:
        if not _is_int(self.sequence) or self.sequence < 0:
            raise ValueError("sequence must be a non-negative int")
        self.failure_ids = _require_str_tuple(
            self.failure_ids, "failure_ids")
        if not self.failure_ids:
            raise ValueError(
                "a proposal must cite at least one failure")
        self.kind = _enum_value(ProposalKind, self.kind, "kind")
        self.status = _enum_value(
            ProposalStatus, self.status, "status")
        _require_str(self.description, "description")
        for name in ("target", "proposed_value", "rationale",
                     "proposed_by", "approver",
                     "approval_override_reason", "rejector",
                     "rejection_reason", "applied_by", "version_tag",
                     "rolled_back_by", "rollback_reason"):
            _require_str(getattr(self, name), name, allow_empty=True)
        if self.kind is ProposalKind.CUE_ADDITION:
            # Target must name a real cue table.  Whether the cue
            # is already present is checked only at proposal
            # creation: after a human applies the change, the cue
            # legitimately exists, and restoring the ledger must
            # not then fail.
            if self.target not in CUE_TABLES:
                raise ValueError(
                    f"cue addition target must be one of "
                    f"{sorted(CUE_TABLES)}, got {self.target!r}")
            _require_str(self.proposed_value, "proposed_value")
            if self.proposed_value != self.proposed_value.strip():
                raise ValueError(
                    "proposed cue must not have surrounding space")
        if not isinstance(self.evaluations, (list, tuple)) or any(
                not isinstance(e, Evaluation)
                for e in self.evaluations):
            raise ValueError(
                "evaluations must be Evaluation instances")
        self.evaluations = tuple(self.evaluations)
        self._validate_status_fields()

    def _validate_status_fields(self) -> None:
        """Status must be backed by the fields that produced it."""
        status = self.status
        if status is ProposalStatus.PROPOSED and self.evaluations:
            raise ValueError(
                "PROPOSED proposal cannot carry evaluations")
        if status in (ProposalStatus.EVALUATED,
                      ProposalStatus.APPROVED,
                      ProposalStatus.APPLIED,
                      ProposalStatus.ROLLED_BACK) \
                and not self.evaluations:
            raise ValueError(
                f"{status.value} proposal has no evaluation")
        if status in (ProposalStatus.APPROVED,
                      ProposalStatus.APPLIED,
                      ProposalStatus.ROLLED_BACK) \
                and not self.approver.strip():
            raise ValueError(
                f"{status.value} proposal has no approver")
        if status is ProposalStatus.REJECTED \
                and not self.rejector.strip():
            raise ValueError("REJECTED proposal has no rejector")
        if status in (ProposalStatus.APPLIED,
                      ProposalStatus.ROLLED_BACK) and (
                not self.applied_by.strip()
                or not self.version_tag.strip()):
            raise ValueError(
                f"{status.value} proposal has no "
                "applied_by/version_tag")
        if status is ProposalStatus.ROLLED_BACK and (
                not self.rolled_back_by.strip()
                or not self.rollback_reason.strip()):
            raise ValueError(
                "ROLLED_BACK proposal has no "
                "rolled_back_by/rollback_reason")
        # Fields from later lifecycle stages must not be present
        # early: a crafted PROPOSED proposal carrying an approver
        # or version tag is not a proposal, it is a forgery.
        early = (ProposalStatus.PROPOSED, ProposalStatus.EVALUATED)
        if status in early and (self.approver or self.rejector
                                or self.applied_by
                                or self.version_tag
                                or self.rolled_back_by):
            raise ValueError(
                f"{status.value} proposal carries later-stage "
                "lifecycle fields")
        if status is ProposalStatus.REJECTED and (
                self.approver or self.applied_by or self.version_tag
                or self.rolled_back_by):
            raise ValueError(
                "REJECTED proposal carries approval/application "
                "fields")
        if status is ProposalStatus.APPROVED and (
                self.applied_by or self.version_tag
                or self.rolled_back_by or self.rejector):
            raise ValueError(
                "APPROVED proposal carries application/rejection "
                "fields")
        if status is ProposalStatus.APPLIED and (
                self.rolled_back_by or self.rollback_reason
                or self.rejector):
            raise ValueError(
                "APPLIED proposal carries rollback/rejection "
                "fields")

    @property
    def proposal_id(self) -> str:
        return f"proposal:{self.sequence}"

    @property
    def latest_evaluation(self) -> Optional[Evaluation]:
        return self.evaluations[-1] if self.evaluations else None

    # -- lifecycle ----------------------------------------------------------

    def record_evaluation(self, evaluation: Evaluation) -> Evaluation:
        if self.status not in (ProposalStatus.PROPOSED,
                               ProposalStatus.EVALUATED):
            raise LifecycleError(
                f"cannot evaluate a {self.status.value} proposal")
        if not isinstance(evaluation, Evaluation):
            raise ValueError("evaluation must be an Evaluation")
        # Re-evaluation appends; earlier evaluations stay visible.
        self.evaluations = self.evaluations + (evaluation,)
        self.status = ProposalStatus.EVALUATED
        return evaluation

    def approve(self, approver: str,
                override_reason: str = "") -> None:
        """Explicit human approval; requires a prior evaluation."""
        _require_str(approver, "approver")
        _require_str(override_reason, "override_reason",
                     allow_empty=True)
        if self.status is ProposalStatus.PROPOSED:
            raise LifecycleError(
                "cannot approve an unevaluated proposal; "
                "evaluate it first")
        if self.status is not ProposalStatus.EVALUATED:
            raise LifecycleError(
                f"cannot approve a {self.status.value} proposal")
        if self.proposed_by and approver == self.proposed_by:
            raise LifecycleError(
                "approver must differ from proposer "
                "(no self-approval)")
        latest = self.latest_evaluation
        if latest is not None and latest.regressed \
                and not override_reason.strip():
            raise LifecycleError(
                "latest evaluation regressed "
                f"(fail {latest.before_fail} -> "
                f"{latest.after_fail}); approving requires an "
                "explicit override_reason")
        self.approver = approver
        self.approval_override_reason = override_reason
        self.status = ProposalStatus.APPROVED

    def reject(self, rejector: str, reason: str = "") -> None:
        _require_str(rejector, "rejector")
        _require_str(reason, "reason", allow_empty=True)
        if self.status not in (ProposalStatus.PROPOSED,
                               ProposalStatus.EVALUATED):
            raise LifecycleError(
                f"cannot reject a {self.status.value} proposal")
        self.rejector = rejector
        self.rejection_reason = reason
        self.status = ProposalStatus.REJECTED

    def apply(self, applied_by: str, version_tag: str) -> None:
        """Record application of an approved proposal.

        This does NOT mutate ``haru_language`` cue tables or any
        other code at runtime.  The actual change is a human
        commit; ``version_tag`` names where it landed (commit,
        release, PR).  Recording application before that commit
        exists would be a false audit trail.
        """
        _require_str(applied_by, "applied_by")
        _require_str(version_tag, "version_tag")
        if self.status is not ProposalStatus.APPROVED:
            raise LifecycleError(
                f"cannot apply a {self.status.value} proposal; "
                "explicit approval is required first")
        self.applied_by = applied_by
        self.version_tag = version_tag
        self.status = ProposalStatus.APPLIED

    def rollback(self, rolled_back_by: str, reason: str) -> None:
        """Record that the human change was reverted."""
        _require_str(rolled_back_by, "rolled_back_by")
        _require_str(reason, "reason")
        if self.status is not ProposalStatus.APPLIED:
            raise LifecycleError(
                f"cannot roll back a {self.status.value} proposal")
        self.rolled_back_by = rolled_back_by
        self.rollback_reason = reason
        self.status = ProposalStatus.ROLLED_BACK

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "proposal_id": self.proposal_id,
            "failure_ids": list(self.failure_ids),
            "kind": self.kind.value,
            "description": self.description,
            "target": self.target,
            "proposed_value": self.proposed_value,
            "rationale": self.rationale,
            "proposed_by": self.proposed_by,
            "status": self.status.value,
            "evaluations": [e.to_dict() for e in self.evaluations],
            "approver": self.approver,
            "approval_override_reason":
                self.approval_override_reason,
            "rejector": self.rejector,
            "rejection_reason": self.rejection_reason,
            "applied_by": self.applied_by,
            "version_tag": self.version_tag,
            "rolled_back_by": self.rolled_back_by,
            "rollback_reason": self.rollback_reason,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "ImprovementProposal":
        _exact_keys(data, {
            "sequence", "proposal_id", "failure_ids", "kind",
            "description", "target", "proposed_value", "rationale",
            "proposed_by", "status", "evaluations", "approver",
            "approval_override_reason", "rejector",
            "rejection_reason", "applied_by", "version_tag",
            "rolled_back_by", "rollback_reason"}, "proposal")
        if not isinstance(data["evaluations"], list):
            raise ValueError("evaluations must be a list")
        proposal = cls(
            sequence=data["sequence"],
            failure_ids=data["failure_ids"], kind=data["kind"],
            description=data["description"], target=data["target"],
            proposed_value=data["proposed_value"],
            rationale=data["rationale"],
            proposed_by=data["proposed_by"], status=data["status"],
            evaluations=tuple(Evaluation.from_dict(e)
                              for e in data["evaluations"]),
            approver=data["approver"],
            approval_override_reason=
            data["approval_override_reason"],
            rejector=data["rejector"],
            rejection_reason=data["rejection_reason"],
            applied_by=data["applied_by"],
            version_tag=data["version_tag"],
            rolled_back_by=data["rolled_back_by"],
            rollback_reason=data["rollback_reason"])
        if data["proposal_id"] != proposal.proposal_id:
            raise ValueError(
                "proposal_id does not recompute from sequence")
        return proposal


def evaluate_proposal(
        proposal: ImprovementProposal,
        regression_fn: Callable[[ImprovementProposal], Any],
        regression_set_id: str = "non-sealed-regression",
        sealed: bool = False) -> Evaluation:
    """Evaluate ``proposal`` with a caller-supplied regression fn.

    ``regression_fn`` receives a copy of the proposal (it cannot
    mutate lifecycle state) and returns before/after pass/fail
    counts over a NON-sealed regression set (see ``_parse_counts``
    for accepted shapes).  The comparison is recorded on the
    proposal, moving it to EVALUATED.  If the function raises or
    returns invalid counts, the proposal is unchanged.
    """
    if not isinstance(proposal, ImprovementProposal):
        raise ValueError("proposal must be an ImprovementProposal")
    if sealed:
        raise LifecycleError(
            "refusing to evaluate against a sealed set; "
            "use a non-sealed regression set")
    if proposal.status not in (ProposalStatus.PROPOSED,
                               ProposalStatus.EVALUATED):
        raise LifecycleError(
            f"cannot evaluate a {proposal.status.value} proposal")
    raw = regression_fn(copy.deepcopy(proposal))
    before_pass, before_fail, after_pass, after_fail = \
        _parse_counts(raw)
    evaluation = Evaluation(
        regression_set_id=regression_set_id,
        before_pass=before_pass, before_fail=before_fail,
        after_pass=after_pass, after_fail=after_fail)
    return proposal.record_evaluation(evaluation)


# ---------------------------------------------------------------------------
# Append-only ledger
# ---------------------------------------------------------------------------

_EVENT_TYPES = (
    "failure_recorded", "proposal_created", "proposal_evaluated",
    "proposal_approved", "proposal_rejected", "proposal_applied",
    "proposal_rolled_back",
)

_STATUS_EVENT = {
    ProposalStatus.PROPOSED: "proposal_created",
    ProposalStatus.EVALUATED: "proposal_evaluated",
    ProposalStatus.APPROVED: "proposal_approved",
    ProposalStatus.REJECTED: "proposal_rejected",
    ProposalStatus.APPLIED: "proposal_applied",
    ProposalStatus.ROLLED_BACK: "proposal_rolled_back",
}


@dataclass(frozen=True)
class LedgerEvent:
    """One append-only ledger event; sequence is the only clock."""

    sequence: int
    event_type: str
    subject_id: str
    actor: str = ""
    detail: str = ""

    def __post_init__(self) -> None:
        if not _is_int(self.sequence) or self.sequence < 0:
            raise ValueError("sequence must be a non-negative int")
        if self.event_type not in _EVENT_TYPES:
            raise ValueError(
                f"event_type must be one of {_EVENT_TYPES}")
        _require_str(self.subject_id, "subject_id")
        _require_str(self.actor, "actor", allow_empty=True)
        _require_str(self.detail, "detail", allow_empty=True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence": self.sequence,
            "event_type": self.event_type,
            "subject_id": self.subject_id,
            "actor": self.actor,
            "detail": self.detail,
        }

    @classmethod
    def from_dict(cls, data: Any) -> "LedgerEvent":
        _exact_keys(data, {"sequence", "event_type", "subject_id",
                           "actor", "detail"}, "ledger event")
        return cls(sequence=data["sequence"],
                   event_type=data["event_type"],
                   subject_id=data["subject_id"],
                   actor=data["actor"], detail=data["detail"])


class ProposalLedger:
    """Append-only failure/proposal ledger (layer 8 state)."""

    def __init__(self) -> None:
        self._failures: list[FailureRecord] = []
        self._proposals: list[ImprovementProposal] = []
        self._events: list[LedgerEvent] = []

    # -- accessors (copies out; ledger state is authoritative) -------------

    @property
    def failures(self) -> tuple[FailureRecord, ...]:
        return tuple(self._failures)

    @property
    def proposals(self) -> tuple[ImprovementProposal, ...]:
        return tuple(copy.deepcopy(p) for p in self._proposals)

    @property
    def events(self) -> tuple[LedgerEvent, ...]:
        return tuple(self._events)

    def failure(self, failure_id: str) -> FailureRecord:
        for record in self._failures:
            if record.failure_id == failure_id:
                return record
        raise KeyError(f"unknown failure {failure_id!r}")

    def proposal(self, proposal_id: str) -> ImprovementProposal:
        return copy.deepcopy(self._proposal_ref(proposal_id))

    def _proposal_ref(self, proposal_id: str) -> ImprovementProposal:
        for proposal in self._proposals:
            if proposal.proposal_id == proposal_id:
                return proposal
        raise KeyError(f"unknown proposal {proposal_id!r}")

    def _append_event(self, event_type: str, subject_id: str,
                      actor: str = "", detail: str = "") -> None:
        self._events.append(LedgerEvent(
            sequence=len(self._events), event_type=event_type,
            subject_id=subject_id, actor=actor, detail=detail))

    # -- failure capture -----------------------------------------------------

    def record_failure(
            self, origin: FailureOrigin | str, source_text: str,
            detail: str = "",
            category: Optional[FailureCategory | str] = None,
            evidence_ids: Iterable[str] = (),
            check_names: Iterable[str] = (),
            gate_decision: Optional[str] = None,
            expected_kind: Optional[str] = None,
            expected_status: Optional[str] = None,
            observed: str = "") -> FailureRecord:
        origin = _enum_value(FailureOrigin, origin, "origin")
        check_names = _require_str_tuple(
            tuple(check_names), "check_names")
        if category is None:
            category = classify_failure(origin, detail, check_names)
        record = FailureRecord(
            sequence=len(self._failures), origin=origin,
            category=category, source_text=source_text,
            detail=detail,
            evidence_ids=_require_str_tuple(
                tuple(evidence_ids), "evidence_ids"),
            check_names=check_names, gate_decision=gate_decision,
            expected_kind=expected_kind,
            expected_status=expected_status, observed=observed)
        self._failures.append(record)
        self._append_event(
            "failure_recorded", record.failure_id,
            detail=f"{record.origin.value}/{record.category.value}")
        return record

    def record_gate_refusal(
            self, refusal: GateRefusal | GateReport,
            source_text: str,
            category: Optional[FailureCategory | str] = None,
            expected_kind: Optional[str] = None,
            expected_status: Optional[str] = None) -> FailureRecord:
        """Capture a gate refusal (FAIL/HOLD/UNVERIFIED report)."""
        report = refusal.report if isinstance(
            refusal, GateRefusal) else refusal
        if not isinstance(report, GateReport):
            raise ValueError(
                "refusal must be a GateRefusal or GateReport")
        if report.decision == "PASS":
            raise ValueError(
                "a PASS gate report is not a failure")
        blocking = [c for c in report.checks
                    if c.status in ("FAIL", "HOLD", "UNVERIFIED")]
        evidence_ids = tuple(dict.fromkeys(
            evidence_id for check in blocking
            for evidence_id in check.evidence_ids))
        detail = "; ".join(
            f"{c.name}={c.status}"
            + (f": {c.reason}" if c.reason else "")
            for c in blocking)
        return self.record_failure(
            FailureOrigin.GATE_REFUSAL, source_text, detail=detail,
            category=category, evidence_ids=evidence_ids,
            check_names=tuple(c.name for c in blocking),
            gate_decision=report.decision,
            expected_kind=expected_kind,
            expected_status=expected_status,
            observed=f"gate {report.decision}")

    def record_contradiction(
            self, contradiction: Any, source_text: str = "",
            detail: str = "") -> FailureRecord:
        """Capture a contradiction (dict or Contradiction-like)."""
        data = contradiction.to_dict() if hasattr(
            contradiction, "to_dict") else contradiction
        if not isinstance(data, dict):
            raise ValueError(
                "contradiction must be a dict or have to_dict()")
        evidence_ids = tuple(dict.fromkeys(
            list(data.get("positive_evidence_ids") or ())
            + list(data.get("negative_evidence_ids") or ())))
        if not detail:
            detail = (
                f"contradiction held ambiguous: "
                f"subject={data.get('subject')!r} "
                f"content={data.get('content')!r}")
        return self.record_failure(
            FailureOrigin.CONTRADICTION, source_text, detail=detail,
            category=FailureCategory.CONTRADICTION,
            evidence_ids=evidence_ids,
            expected_status="AMBIGUOUS_HELD",
            observed=str(data.get("status") or ""))

    def record_correction(
            self, source_text: str, detail: str = "",
            superseded_record_id: str = "",
            evidence_ids: Iterable[str] = (),
            category: Optional[FailureCategory | str] = None,
            expected_kind: Optional[str] = None,
            expected_status: Optional[str] = None
            ) -> FailureRecord:
        if superseded_record_id:
            detail = (detail + " " if detail else "") + \
                f"supersedes {superseded_record_id}"
        return self.record_failure(
            FailureOrigin.CORRECTION, source_text, detail=detail,
            category=category, evidence_ids=evidence_ids,
            expected_kind=expected_kind,
            expected_status=expected_status)

    def record_confident_error(
            self, source_text: str, detail: str = "",
            evidence_ids: Iterable[str] = (),
            category: Optional[FailureCategory | str] = None,
            expected_kind: Optional[str] = None,
            expected_status: Optional[str] = None,
            observed: str = "") -> FailureRecord:
        """Capture a reported confident error (asserted but wrong)."""
        return self.record_failure(
            FailureOrigin.CONFIDENT_ERROR, source_text,
            detail=detail, category=category,
            evidence_ids=evidence_ids,
            expected_kind=expected_kind,
            expected_status=expected_status, observed=observed)

    # -- proposal creation ---------------------------------------------------

    def propose(
            self, failure_ids: Iterable[str],
            kind: ProposalKind | str, description: str,
            target: str = "", proposed_value: str = "",
            rationale: str = "", proposed_by: str = ""
            ) -> ImprovementProposal:
        failure_ids = _require_str_tuple(
            tuple(failure_ids), "failure_ids")
        for failure_id in failure_ids:
            self.failure(failure_id)  # must cite recorded failures
        proposal = ImprovementProposal(
            sequence=len(self._proposals), failure_ids=failure_ids,
            kind=kind, description=description, target=target,
            proposed_value=proposed_value, rationale=rationale,
            proposed_by=proposed_by)
        self._proposals.append(proposal)
        self._append_event(
            "proposal_created", proposal.proposal_id,
            actor=proposed_by,
            detail=f"{proposal.kind.value}: {description}")
        return copy.deepcopy(proposal)

    def propose_cue_addition(
            self, failure_ids: Iterable[str], cue: str,
            table: str = "HEARSAY_CUES", rationale: str = "",
            proposed_by: str = "") -> ImprovementProposal:
        """Propose adding ``cue`` to a haru_language cue table.

        Proposal only: the table is read to check the cue is not
        already present, and is never mutated here or on apply.
        """
        if table not in CUE_TABLES:
            raise ValueError(
                f"table must be one of {sorted(CUE_TABLES)}")
        _require_str(cue, "cue")
        if cue != cue.strip():
            raise ValueError("cue must not have surrounding space")
        if cue in CUE_TABLES[table]:
            raise ValueError(
                f"cue {cue!r} is already in {table}; "
                "proposing it would be a no-op")
        return self.propose(
            failure_ids, ProposalKind.CUE_ADDITION,
            description=f"add cue {cue!r} to {table}",
            target=table, proposed_value=cue,
            rationale=rationale, proposed_by=proposed_by)

    def propose_rule_change(
            self, failure_ids: Iterable[str], description: str,
            target: str = "", rationale: str = "",
            proposed_by: str = "") -> ImprovementProposal:
        return self.propose(
            failure_ids, ProposalKind.RULE_CHANGE,
            description=description, target=target,
            rationale=rationale, proposed_by=proposed_by)

    # -- lifecycle (ledger-authoritative wrappers) ---------------------------

    def evaluate(
            self, proposal_id: str,
            regression_fn: Callable[[ImprovementProposal], Any],
            regression_set_id: str = "non-sealed-regression",
            sealed: bool = False) -> Evaluation:
        proposal = self._proposal_ref(proposal_id)
        evaluation = evaluate_proposal(
            proposal, regression_fn,
            regression_set_id=regression_set_id, sealed=sealed)
        self._append_event(
            "proposal_evaluated", proposal_id,
            detail=(f"{regression_set_id}: pass "
                    f"{evaluation.before_pass}->"
                    f"{evaluation.after_pass}, fail "
                    f"{evaluation.before_fail}->"
                    f"{evaluation.after_fail}"))
        return evaluation

    def approve(self, proposal_id: str, approver: str,
                override_reason: str = "") -> ImprovementProposal:
        proposal = self._proposal_ref(proposal_id)
        proposal.approve(approver, override_reason=override_reason)
        self._append_event(
            "proposal_approved", proposal_id, actor=approver,
            detail=override_reason)
        return copy.deepcopy(proposal)

    def reject(self, proposal_id: str, rejector: str,
               reason: str = "") -> ImprovementProposal:
        proposal = self._proposal_ref(proposal_id)
        proposal.reject(rejector, reason=reason)
        self._append_event(
            "proposal_rejected", proposal_id, actor=rejector,
            detail=reason)
        return copy.deepcopy(proposal)

    def apply(self, proposal_id: str, applied_by: str,
              version_tag: str) -> ImprovementProposal:
        """Record application; does not mutate any cue table."""
        proposal = self._proposal_ref(proposal_id)
        proposal.apply(applied_by, version_tag)
        self._append_event(
            "proposal_applied", proposal_id, actor=applied_by,
            detail=f"version_tag={version_tag}")
        return copy.deepcopy(proposal)

    def rollback(self, proposal_id: str, rolled_back_by: str,
                 reason: str) -> ImprovementProposal:
        proposal = self._proposal_ref(proposal_id)
        proposal.rollback(rolled_back_by, reason)
        self._append_event(
            "proposal_rolled_back", proposal_id,
            actor=rolled_back_by, detail=reason)
        return copy.deepcopy(proposal)

    # -- regression specs / summary ------------------------------------------

    def regression_specs(self) -> list[dict[str, Any]]:
        return [generate_regression_test_spec(f)
                for f in self._failures]

    def stats(self) -> dict[str, Any]:
        by_category: dict[str, int] = {}
        for record in self._failures:
            by_category[record.category.value] = \
                by_category.get(record.category.value, 0) + 1
        by_status: dict[str, int] = {}
        for proposal in self._proposals:
            by_status[proposal.status.value] = \
                by_status.get(proposal.status.value, 0) + 1
        return {
            "failures": len(self._failures),
            "failures_by_category": by_category,
            "proposals": len(self._proposals),
            "proposals_by_status": by_status,
            "events": len(self._events),
            "automatic_self_modification": False,
        }

    # -- checkpoint / restore --------------------------------------------------

    def checkpoint(self) -> dict[str, Any]:
        """JSON-serializable exact snapshot of the ledger."""
        return {
            "format": "haru-learning-v1",
            "failures": [f.to_dict() for f in self._failures],
            "proposals": [p.to_dict() for p in self._proposals],
            "events": [e.to_dict() for e in self._events],
        }

    def checkpoint_json(self) -> str:
        return json.dumps(self.checkpoint(), ensure_ascii=False,
                          sort_keys=True)

    @classmethod
    def restore(cls, checkpoint: dict[str, Any]) -> "ProposalLedger":
        """Restore a checkpoint, validating integrity strictly.

        Sequences must be contiguous from 0, proposals must cite
        recorded failures, every event must reference a recorded
        subject, and each proposal's status/evaluation count must
        be backed by its event history.  No authenticity check:
        a checkpoint proves internal consistency, not origin.
        """
        _exact_keys(checkpoint,
                    {"format", "failures", "proposals", "events"},
                    "learning checkpoint")
        if checkpoint["format"] != "haru-learning-v1":
            raise ValueError("unknown learning checkpoint format")
        for name in ("failures", "proposals", "events"):
            if not isinstance(checkpoint[name], list):
                raise ValueError(f"checkpoint {name} must be a list")
        failures = [FailureRecord.from_dict(f)
                    for f in checkpoint["failures"]]
        proposals = [ImprovementProposal.from_dict(p)
                     for p in checkpoint["proposals"]]
        events = [LedgerEvent.from_dict(e)
                  for e in checkpoint["events"]]
        for index, record in enumerate(failures):
            if record.sequence != index:
                raise ValueError(
                    "failure sequences must be contiguous from 0")
        for index, proposal in enumerate(proposals):
            if proposal.sequence != index:
                raise ValueError(
                    "proposal sequences must be contiguous from 0")
            for failure_id in proposal.failure_ids:
                if failure_id not in {f.failure_id
                                      for f in failures}:
                    raise ValueError(
                        f"proposal cites unknown failure "
                        f"{failure_id!r}")
        for index, event in enumerate(events):
            if event.sequence != index:
                raise ValueError(
                    "event sequences must be contiguous from 0")
        subjects = {f.failure_id for f in failures} | \
            {p.proposal_id for p in proposals}
        for event in events:
            if event.subject_id not in subjects:
                raise ValueError(
                    f"event references unknown subject "
                    f"{event.subject_id!r}")
            if event.event_type == "failure_recorded" and \
                    not event.subject_id.startswith("failure:"):
                raise ValueError(
                    "failure_recorded event subject is not a failure")
            if event.event_type != "failure_recorded" and \
                    not event.subject_id.startswith("proposal:"):
                raise ValueError(
                    "proposal event subject is not a proposal")
        recorded = [e.subject_id for e in events
                    if e.event_type == "failure_recorded"]
        if recorded != [f.failure_id for f in failures]:
            raise ValueError(
                "failure_recorded events do not match failures")
        for proposal in proposals:
            own = [e for e in events
                   if e.subject_id == proposal.proposal_id]
            if not own or own[0].event_type != "proposal_created":
                raise ValueError(
                    f"{proposal.proposal_id} has no creation event")
            if own[-1].event_type != _STATUS_EVENT[proposal.status]:
                raise ValueError(
                    f"{proposal.proposal_id} status "
                    f"{proposal.status.value} is not backed by its "
                    f"last event {own[-1].event_type}")
            evaluated = [e for e in own
                         if e.event_type == "proposal_evaluated"]
            if len(evaluated) != len(proposal.evaluations):
                raise ValueError(
                    f"{proposal.proposal_id} evaluation count does "
                    "not match its evaluated events")
            # Event history must be a valid lifecycle path:
            # created, evaluated*, then at most one of
            # approved/rejected, then applied, then rolled_back.
            types = [e.event_type for e in own]
            rest = types[1:]
            while rest and rest[0] == "proposal_evaluated":
                rest = rest[1:]
            valid_tails = (
                [], ["proposal_approved"], ["proposal_rejected"],
                ["proposal_approved", "proposal_applied"],
                ["proposal_approved", "proposal_applied",
                 "proposal_rolled_back"])
            if rest not in valid_tails:
                raise ValueError(
                    f"{proposal.proposal_id} event history is not "
                    f"a valid lifecycle path: {types}")
        ledger = cls()
        ledger._failures = failures
        ledger._proposals = proposals
        ledger._events = events
        return ledger

    @classmethod
    def restore_json(cls, text: str) -> "ProposalLedger":
        return cls.restore(json.loads(text))
