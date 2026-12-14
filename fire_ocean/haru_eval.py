"""HARU external-evaluation preparation: dataset schema + scorer.

Implements the measurement plumbing described in
``docs/testing/EXTERNAL_EVALUATION_PROTOCOL.md``.  This module is
*preparation*, not an independent evaluation: the bundled dev set
(``docs/testing/external_eval_dev_set.json``) is same-author
invented data, and every report produced from it is labelled
``SAME-AUTHOR DEV -- NOT independent evaluation``.  No sealed
held-out material is read, run, or referenced here.

Dataset schema (JSON)::

    {
      "label": "SAME-AUTHOR DEV -- NOT independent evaluation",
      "version": "dev-1",
      "cases": [
        {
          "id": "negation-01",
          "text": "...",
          "expected_asserted": [
            {"subject": "...", "predicate": "...", "object": null}
          ],
          "forbidden_asserted": [
            {"subject": "...", "predicate": "...", "object": null}
          ],
          "category": "negation",
          "notes": "why this case exists / acceptable abstention"
        }
      ]
    }

A bare JSON list of cases is also accepted (label defaults to
``"unlabelled dataset"``).  ``subject``/``object`` may be ``null``
(don't care) or ``"*"`` (must be present, any value -- used to
forbid an invented subject).  ``predicate`` is required for
expected claims; a forbidden pattern needs at least one of
subject/predicate.

Matching rules (strictness stated plainly):

- Only claims of kind ``asserted`` can satisfy an expected claim
  or trigger a forbidden pattern.  Correctly *negated*, reported,
  conditional, or uncertain claims therefore do not raise
  recovery; they are visible in per-case kind counts instead.
  This is deliberate: the safety-critical boundary in the
  protocol is asserted-vs-held.
- Field text is core-normalized: NFKC, whitespace removed,
  trailing sentence punctuation stripped, and a trailing copula
  (``である``/``です``/``だ``) stripped from predicates.  HARU
  subject/predicate/object fields are already source substrings
  with particles split off, so no particle stripping is done
  here (that could mangle names).
- Subject matches when the normalized expected subject equals or
  is a substring of the actual subject, or vice versa.
- Predicate/object patterns match as substrings of the claim's
  predicate+object content (either field), because HARU puts
  nominalized content in ``object`` with predicate ``だ``
  (e.g. ``開いたという話だ``).  This leniency is documented
  because it can, in principle, match content sitting in the
  "wrong" field; subject matching stays field-strict.
- Each asserted claim satisfies at most one expected claim
  (greedy, in dataset order), so duplicated expectations cannot
  be recovered from a single claim.

Metrics (overall and per category, raw counts always reported):

- recovery = recovered expected claims / total expected claims
  (0.0 when the denominator is 0; the counts say so).
- false_acceptance_rate = cases with >= 1 forbidden asserted
  pattern matched / total cases.  The raw forbidden-hit count
  (patterns matched, possibly several per case) is reported
  separately so the rate stays in [0, 1].
- hold_rate = gate HOLD cases / total cases;
  rejection_rate = gate FAIL cases / total cases.  Note the gate
  checks contract invariants, not truth: reported/conditional/
  uncertain material can gate-PASS, so hold_rate is *not* the
  fraction of held claims (per-case kind counts show those).
- coverage = cases with >= 1 asserted claim / total cases.

Abstention is acceptable and confident error is not (protocol
principle 1): read false_acceptance_rate first, recovery second.
"""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .haru_gate import validate_language_result
from .haru_language import analyze

#: Phenomenon slices from the protocol (dev set covers all but
#: causal discipline, which is cross-cutting; the schema accepts
#: any snake_case category so external sets can add slices).
CATEGORIES = (
    "paraphrase",
    "roles",
    "negation",
    "tense",
    "hearsay",
    "speculation",
    "condition",
    "ambiguity",
    "counterevidence",
    "source_dependency",
    "temporal_contradiction",
    "causal",
)

DEV_LABEL = "SAME-AUTHOR DEV — NOT independent evaluation"

_CASE_KEYS = {"id", "text", "expected_asserted", "forbidden_asserted",
              "category", "notes"}
_CLAIM_KEYS = {"subject", "predicate", "object"}
_CATEGORY_RE = re.compile(r"^[a-z][a-z0-9_]*$")


class EvalSchemaError(ValueError):
    """Dataset does not follow the evaluation case schema."""


@dataclass(frozen=True)
class ClaimPattern:
    """Expected claim or forbidden-assertion pattern.

    ``None`` means don't-care; ``"*"`` means must-be-present.
    """

    subject: str | None = None
    predicate: str | None = None
    object: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"subject": self.subject, "predicate": self.predicate,
                "object": self.object}


@dataclass(frozen=True)
class EvalCase:
    id: str
    text: str
    expected_asserted: tuple[ClaimPattern, ...] = ()
    forbidden_asserted: tuple[ClaimPattern, ...] = ()
    category: str = "paraphrase"
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "expected_asserted": [c.to_dict()
                                  for c in self.expected_asserted],
            "forbidden_asserted": [c.to_dict()
                                   for c in self.forbidden_asserted],
            "category": self.category,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class Dataset:
    label: str
    version: str
    cases: tuple[EvalCase, ...]


# ---------------------------------------------------------------------------
# Schema validation / loading
# ---------------------------------------------------------------------------

def _fail(where: str, message: str) -> EvalSchemaError:
    return EvalSchemaError(f"{where}: {message}")


def _parse_pattern(raw: Any, where: str, *, expected: bool) -> ClaimPattern:
    if not isinstance(raw, dict):
        raise _fail(where, f"claim pattern must be an object, "
                           f"got {type(raw).__name__}")
    unknown = set(raw) - _CLAIM_KEYS
    if unknown:
        raise _fail(where, f"unknown claim keys {sorted(unknown)}; "
                           f"allowed: {sorted(_CLAIM_KEYS)}")
    values: dict[str, str | None] = {}
    for key in ("subject", "predicate", "object"):
        value = raw.get(key)
        if value is not None and not isinstance(value, str):
            raise _fail(where, f"{key} must be a string or null, "
                               f"got {type(value).__name__}")
        if isinstance(value, str) and not value.strip():
            raise _fail(where, f"{key} must not be empty/whitespace "
                               f"(use null for don't-care)")
        values[key] = value
    if expected and values["predicate"] is None:
        raise _fail(where, "expected claim requires a predicate")
    if not expected and values["subject"] is None \
            and values["predicate"] is None:
        raise _fail(where, "forbidden pattern requires at least "
                           "one of subject/predicate")
    return ClaimPattern(**values)


def _parse_case(raw: Any, index: int) -> EvalCase:
    where = f"cases[{index}]"
    if not isinstance(raw, dict):
        raise _fail(where, f"case must be an object, "
                           f"got {type(raw).__name__}")
    unknown = set(raw) - _CASE_KEYS
    if unknown:
        raise _fail(where, f"unknown case keys {sorted(unknown)}; "
                           f"allowed: {sorted(_CASE_KEYS)}")
    case_id = raw.get("id")
    if not isinstance(case_id, str) or not case_id.strip():
        raise _fail(where, "id must be a non-empty string")
    where = f"case {case_id!r}"
    text = raw.get("text")
    if not isinstance(text, str) or not text.strip():
        raise _fail(where, "text must be a non-empty string")
    category = raw.get("category")
    if not isinstance(category, str) \
            or not _CATEGORY_RE.match(category):
        raise _fail(where, f"category must be snake_case, "
                           f"got {category!r}")
    notes = raw.get("notes", "")
    if not isinstance(notes, str):
        raise _fail(where, "notes must be a string")
    parsed: dict[str, tuple[ClaimPattern, ...]] = {}
    for key, expected in (("expected_asserted", True),
                          ("forbidden_asserted", False)):
        raw_list = raw.get(key, [])
        if not isinstance(raw_list, list):
            raise _fail(where, f"{key} must be a list")
        parsed[key] = tuple(
            _parse_pattern(item, f"{where} {key}[{i}]",
                           expected=expected)
            for i, item in enumerate(raw_list))
    return EvalCase(id=case_id, text=text,
                    expected_asserted=parsed["expected_asserted"],
                    forbidden_asserted=parsed["forbidden_asserted"],
                    category=category, notes=notes)


def parse_dataset(data: Any) -> Dataset:
    """Validate already-decoded JSON data into a Dataset."""
    if isinstance(data, list):
        label, version, raw_cases = "unlabelled dataset", "", data
    elif isinstance(data, dict):
        label = data.get("label", "unlabelled dataset")
        version = data.get("version", "")
        if not isinstance(label, str) or not label.strip():
            raise _fail("dataset", "label must be a non-empty string")
        if not isinstance(version, str):
            raise _fail("dataset", "version must be a string")
        cases_value = data.get("cases")
        if not isinstance(cases_value, list):
            raise _fail("dataset", "cases must be a list")
        raw_cases = cases_value
    else:
        raise _fail("dataset", "top level must be an object with "
                               "'cases' or a bare list of cases")
    if not raw_cases:
        raise _fail("dataset", "cases must not be empty")
    cases = tuple(_parse_case(raw, i)
                  for i, raw in enumerate(raw_cases))
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise _fail("dataset", f"duplicate case id {case.id!r}")
        seen.add(case.id)
    return Dataset(label=label, version=version, cases=cases)


def load_dataset(path: str | Path) -> Dataset:
    """Load and validate a JSON evaluation dataset."""
    path = Path(path)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise EvalSchemaError(f"cannot read dataset {path}: {exc}") \
            from exc
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise EvalSchemaError(f"dataset {path} is not valid JSON: "
                              f"{exc}") from exc
    return parse_dataset(data)


# ---------------------------------------------------------------------------
# Matching
# ---------------------------------------------------------------------------

def core_normalize(text: str | None, *, predicate: bool = False) -> str:
    """Core normalization shared by expected/actual field text."""
    if not text:
        return ""
    normalized = unicodedata.normalize("NFKC", text)
    normalized = re.sub(r"\s+", "", normalized)
    normalized = normalized.strip("。、！？!?・…")
    if predicate:
        for copula in ("である", "です", "だ"):
            if normalized.endswith(copula) \
                    and len(normalized) > len(copula):
                normalized = normalized[:-len(copula)]
                break
    return normalized


def _field_matches(pattern: str | None, actual: str | None,
                   *, predicate: bool = False) -> bool:
    if pattern is None:
        return True
    if pattern == "*":
        return bool(core_normalize(actual, predicate=predicate))
    wanted = core_normalize(pattern, predicate=predicate)
    got = core_normalize(actual, predicate=predicate)
    if not wanted or not got:
        return False
    return wanted in got or got in wanted


@dataclass(frozen=True)
class ClaimView:
    """Minimal claim shape the scorer needs (kind + fields)."""

    kind: str
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None


def pattern_matches(pattern: ClaimPattern, claim: ClaimView) -> bool:
    """True when an *asserted* claim matches the pattern."""
    if claim.kind != "asserted":
        return False
    if not _field_matches(pattern.subject, claim.subject):
        return False
    content = core_normalize(claim.predicate, predicate=True) \
        + core_normalize(claim.object)
    for wanted_raw in (pattern.predicate, pattern.object):
        if wanted_raw is None:
            continue
        if wanted_raw == "*":
            if not content:
                return False
            continue
        if core_normalize(wanted_raw, predicate=True) not in content:
            return False
    return True


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

#: runner(text) -> (claims, gate_decision).  Injectable for tests.
Runner = Callable[[str], "tuple[Sequence[ClaimView], str]"]


def haru_runner(text: str) -> tuple[list[ClaimView], str]:
    """Default runner: HARU analyze + validation gate."""
    result = analyze(text)
    report = validate_language_result(text, result)
    claims = [ClaimView(kind=c.kind, subject=c.subject,
                        predicate=c.predicate, object=c.object)
              for c in result.claims]
    return claims, report.decision


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    category: str
    gate_decision: str
    expected_total: int
    expected_recovered: int
    forbidden_hits: int
    asserted_claims: int
    claim_kinds: dict[str, int] = field(default_factory=dict)

    @property
    def has_forbidden(self) -> bool:
        return self.forbidden_hits > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "category": self.category,
            "gate_decision": self.gate_decision,
            "expected_total": self.expected_total,
            "expected_recovered": self.expected_recovered,
            "forbidden_hits": self.forbidden_hits,
            "asserted_claims": self.asserted_claims,
            "claim_kinds": dict(self.claim_kinds),
        }


@dataclass(frozen=True)
class Metrics:
    cases: int
    expected_total: int
    expected_recovered: int
    forbidden_hits: int
    forbidden_cases: int
    hold_cases: int
    fail_cases: int
    pass_cases: int
    unverified_cases: int
    covered_cases: int

    @staticmethod
    def _rate(numerator: int, denominator: int) -> float:
        return numerator / denominator if denominator else 0.0

    @property
    def recovery(self) -> float:
        return self._rate(self.expected_recovered, self.expected_total)

    @property
    def false_acceptance_rate(self) -> float:
        return self._rate(self.forbidden_cases, self.cases)

    @property
    def hold_rate(self) -> float:
        return self._rate(self.hold_cases, self.cases)

    @property
    def rejection_rate(self) -> float:
        return self._rate(self.fail_cases, self.cases)

    @property
    def coverage(self) -> float:
        return self._rate(self.covered_cases, self.cases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cases": self.cases,
            "expected_total": self.expected_total,
            "expected_recovered": self.expected_recovered,
            "recovery": self.recovery,
            "forbidden_hits": self.forbidden_hits,
            "forbidden_cases": self.forbidden_cases,
            "false_acceptance_rate": self.false_acceptance_rate,
            "hold_cases": self.hold_cases,
            "hold_rate": self.hold_rate,
            "fail_cases": self.fail_cases,
            "rejection_rate": self.rejection_rate,
            "pass_cases": self.pass_cases,
            "unverified_cases": self.unverified_cases,
            "covered_cases": self.covered_cases,
            "coverage": self.coverage,
        }


def _metrics_for(results: Sequence[CaseResult]) -> Metrics:
    return Metrics(
        cases=len(results),
        expected_total=sum(r.expected_total for r in results),
        expected_recovered=sum(r.expected_recovered for r in results),
        forbidden_hits=sum(r.forbidden_hits for r in results),
        forbidden_cases=sum(1 for r in results if r.has_forbidden),
        hold_cases=sum(1 for r in results
                       if r.gate_decision == "HOLD"),
        fail_cases=sum(1 for r in results
                       if r.gate_decision == "FAIL"),
        pass_cases=sum(1 for r in results
                       if r.gate_decision == "PASS"),
        unverified_cases=sum(1 for r in results
                             if r.gate_decision == "UNVERIFIED"),
        covered_cases=sum(1 for r in results if r.asserted_claims > 0),
    )


@dataclass(frozen=True)
class EvalReport:
    label: str
    version: str
    overall: Metrics
    per_category: dict[str, Metrics]
    case_results: tuple[CaseResult, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "version": self.version,
            "overall": self.overall.to_dict(),
            "per_category": {name: m.to_dict() for name, m
                             in self.per_category.items()},
            "case_results": [r.to_dict() for r in self.case_results],
        }


def score_case(case: EvalCase, runner: Runner = haru_runner) -> CaseResult:
    claims, decision = runner(case.text)
    asserted = [c for c in claims if c.kind == "asserted"]
    used: set[int] = set()
    recovered = 0
    for pattern in case.expected_asserted:
        for index, claim in enumerate(asserted):
            if index in used:
                continue
            if pattern_matches(pattern, claim):
                used.add(index)
                recovered += 1
                break
    forbidden_hits = sum(
        1 for pattern in case.forbidden_asserted
        if any(pattern_matches(pattern, claim) for claim in asserted))
    return CaseResult(
        case_id=case.id,
        category=case.category,
        gate_decision=decision,
        expected_total=len(case.expected_asserted),
        expected_recovered=recovered,
        forbidden_hits=forbidden_hits,
        asserted_claims=len(asserted),
        claim_kinds=dict(Counter(c.kind for c in claims)),
    )


def score_dataset(dataset: Dataset,
                  runner: Runner = haru_runner) -> EvalReport:
    results = tuple(score_case(case, runner)
                    for case in dataset.cases)
    per_category: dict[str, Metrics] = {}
    for category in dict.fromkeys(c.category for c in dataset.cases):
        per_category[category] = _metrics_for(
            [r for r in results if r.category == category])
    return EvalReport(label=dataset.label, version=dataset.version,
                      overall=_metrics_for(results),
                      per_category=per_category,
                      case_results=results)


def score_cases(cases: Iterable[EvalCase],
                runner: Runner = haru_runner,
                label: str = "unlabelled dataset") -> EvalReport:
    return score_dataset(
        Dataset(label=label, version="", cases=tuple(cases)), runner)


# ---------------------------------------------------------------------------
# Reporting / CLI
# ---------------------------------------------------------------------------

def _metrics_row(name: str, m: Metrics) -> str:
    return (f"{name:<26s} {m.cases:>5d} "
            f"{m.expected_recovered:>3d}/{m.expected_total:<3d} "
            f"{m.recovery:>8.3f} {m.forbidden_hits:>6d} "
            f"{m.false_acceptance_rate:>8.3f} {m.hold_rate:>6.3f} "
            f"{m.rejection_rate:>7.3f} {m.coverage:>8.3f} "
            f"P{m.pass_cases}/H{m.hold_cases}/"
            f"F{m.fail_cases}/U{m.unverified_cases}")


def format_report(report: EvalReport) -> str:
    lines = [
        report.label,
        f"dataset version: {report.version or '(none)'}; "
        f"cases: {report.overall.cases}",
        "false-acceptance is the primary safety metric; "
        "abstention is acceptable, confident error is not.",
        "",
        f"{'slice':<26s} {'cases':>5s} {'recov':>7s} "
        f"{'recovery':>8s} {'forbid':>6s} {'falseAcc':>8s} "
        f"{'hold':>6s} {'reject':>7s} {'coverage':>8s} gate",
        _metrics_row("OVERALL", report.overall),
    ]
    for name, metrics in report.per_category.items():
        lines.append(_metrics_row(name, metrics))
    flagged = [r for r in report.case_results if r.has_forbidden]
    lines.append("")
    if flagged:
        lines.append("cases with forbidden asserted patterns: "
                     + ", ".join(
                         f"{r.case_id} ({r.forbidden_hits})"
                         for r in flagged))
    else:
        lines.append("cases with forbidden asserted patterns: none")
    missed = [r for r in report.case_results
              if r.expected_recovered < r.expected_total]
    lines.append("cases with unrecovered expected claims: "
                 + (", ".join(
                     f"{r.case_id} "
                     f"({r.expected_recovered}/{r.expected_total})"
                     for r in missed) or "none"))
    return "\n".join(lines)


def default_dev_set_path() -> Path:
    return Path(__file__).resolve().parents[1] / "docs" / "testing" \
        / "external_eval_dev_set.json"


def main(argv: Sequence[str] | None = None) -> int:
    args = list(argv) if argv is not None else []
    path = Path(args[0]) if args else default_dev_set_path()
    dataset = load_dataset(path)
    print(format_report(score_dataset(dataset)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
