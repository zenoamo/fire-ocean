"""Name why a hypothesis-class rejection is not yet an answer.

The labels are a human prior.  Nothing in this module is a rule
the data invented, and ``discovered_rules`` stays empty so that
fact is visible.  The class, the word length, and the acceptance
gate are the ones already fixed in ``structure_search`` and
``docs/limit-discovery.md``.  This layer does not retune them.

A half-covered identity is recorded and is not a label.  The
earlier measurement found that same gate on maps with no shared
generator and on an involution, and it was not adopted.

Labels, in the order the rules are applied:

- CONTRADICTED: two objects were observed for one subject and
  relation, or a hypothesis fit the training edges and the
  validation answers disagreed, and no earlier rule applied.
- UNIDENTIFIED: more than one allowed hypothesis clears the
  existing gate, or the gate and the class's ranking disagree.
- SUPPORTED: the class accepts, and exactly one hypothesis
  clears that same gate.  Sufficient for that procedural
  claim.  Not sufficient for the probe answers being right.
- INSUFFICIENT_EVIDENCE: the class rejects, coverage is
  consulted, and some known relation is not total.  A missing
  pair is not a report that the pair has no value, and it is
  not a report that the class cannot express a completion.
- UNKNOWN: the class rejects, the observation is total, and
  no validation contradiction was recorded.  This is not a
  proof that the observations are unstructured.

A word of length at most 3 that is the identity on every
entity is recorded and is not a status.  It does not say the
hypothesis class cannot express the observation.

Expressibility is a second axis.  It refits the declared
class on the observation under judgment and reads training
consistency only.  It does not read the acceptance bit and
does not read the word scan.  The consistency bar is the
existing training gate, reused so this axis does not invent
a second threshold.

- CLASS_CONSISTENT: the observation is total, and some allowed
  hypothesis other than majority has training consistency at
  least that bar.
- CLASS_INEXPRESSIBLE: the observation is total, at least one
  such hypothesis was constructed, and every one of them is
  below the bar.  A rejected fit is not this result.  A short
  identity is not this result.
- UNCLASSIFIED: the observation is not a total function, or
  no hypothesis was constructed.  Unobserved pairs are not
  judged.

``confidence_assigned`` is true only for SUPPORTED, and the
number is the class-internal posterior gap.  It is not a
probability that the class contains the truth.  The other
labels refuse a confidence number.
"""

from __future__ import annotations

from dataclasses import dataclass

from .graph import Triple
from .limit_report import observation_coverage, residual_scan
from .structure_search import (SearchConfig, SearchResult, score_hypotheses,
                               search_structure)


# Mirrors the literal in search_structure.  It is not a new gate.
TRAIN_CONSISTENCY = 0.999
# Same bound as the predeclared primary scan.  Not refit.
WORD_LENGTH = 3

SUPPORTED = "SUPPORTED"
CONTRADICTED = "CONTRADICTED"
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
UNIDENTIFIED = "UNIDENTIFIED"
UNKNOWN = "UNKNOWN"

# Expressibility axis.  Not inferred from the fit axis.
CLASS_CONSISTENT = "CLASS_CONSISTENT"
CLASS_INEXPRESSIBLE = "CLASS_INEXPRESSIBLE"
UNCLASSIFIED = "UNCLASSIFIED"

RULE_SOURCE = "human_prior"
LABELS = (
    SUPPORTED, CONTRADICTED, INSUFFICIENT_EVIDENCE,
    UNIDENTIFIED, UNKNOWN,
)
EXPRESSIBILITY = (
    CLASS_CONSISTENT, CLASS_INEXPRESSIBLE, UNCLASSIFIED,
)


@dataclass(frozen=True)
class LimitDiagnosis:
    """One reading of a fixed observation.  Probe labels are absent."""

    status: str
    rule_source: str
    discovered_rules: tuple[str, ...]
    class_accepted: bool
    class_family: str | None
    class_detail: str
    passing: tuple[tuple[str, str], ...]
    contradicted: tuple[tuple[str, str], ...]
    leading_failure: tuple[str, ...]
    conflicts: tuple[str, ...]
    unobserved_relations: tuple[str, ...]
    n_entities: int
    n_relations: int
    min_defined: int
    coverage_total: bool
    exact_laws: tuple[str, ...]
    fragment_laws: tuple[str, ...]
    best_fragment_verified: int
    class_posterior_gap: float
    confidence_assigned: bool
    confidence_note: str
    gate_mirror_ok: bool
    use_coverage: bool
    fit_rejected: bool
    expressibility: str
    expressibility_basis: str
    max_class_consistency: float | None

    def fragment_at(self, min_verified: int) -> bool:
        """Descriptive.  Not consulted by ``status``."""
        return self.best_fragment_verified >= min_verified


def _rank(row: dict) -> tuple:
    return (
        row["val_utility"], row["val_conditional"], row["val_coverage"],
        row["train_score"], -row["n_factors"], row["family"], row["detail"],
    )


def _failures(row: dict, majority_utility: float,
              config: SearchConfig) -> tuple[str, ...]:
    failed = []
    if row["train_score"] < TRAIN_CONSISTENCY:
        failed.append("train_consistency")
    if row["val_answered"] < config.min_answered:
        failed.append("val_answered")
    if row["val_conditional"] < config.min_conditional:
        failed.append("val_conditional")
    if row["val_coverage"] < config.min_coverage:
        failed.append("val_coverage")
    if not row["val_utility"] > majority_utility + config.margin:
        failed.append("margin")
    return tuple(failed)


def _passes(row: dict, majority_utility: float, config: SearchConfig) -> bool:
    return (row["allowed"] and row["family"] != "majority"
            and not _failures(row, majority_utility, config))


def _note(status: str, *, coverage_total: bool) -> tuple[bool, str]:
    if status == SUPPORTED:
        return True, (
            "class-internal posterior gap; not a probability "
            "that the hypothesis class contains the truth, "
            "and not a probability that probe answers are right"
        )
    if status == INSUFFICIENT_EVIDENCE:
        return False, (
            "at least one known relation is not total; "
            "a missing pair is not evidence that it has no value"
        )
    if status == UNKNOWN and not coverage_total:
        return False, (
            "coverage was not consulted; at least one entity is "
            "missing; this is not proof that no structure exists"
        )
    if status == UNKNOWN:
        return False, (
            "the fit rejected a total observation without a "
            "recorded validation contradiction; this is not "
            "proof that the class cannot express it"
        )
    if status == CONTRADICTED:
        return False, (
            "a conflict or a validation disagreement is named; "
            "no degree of falsehood is assigned"
        )
    return False, (
        "more than one hypothesis cleared the gate, or the gate "
        "and the class ranking disagree; no single confidence"
    )


def _best_class_consistency(observed: list[Triple],
                            entities: list[str] | tuple[str, ...],
                            *, seed: int, config: SearchConfig):
    """Refit the declared class.  Validation fields are ignored.

    The scorer divides by the validation length, so the
    observation is passed as validation too.  Only training
    consistency is read.  That score does not apply the
    acceptance gate.
    """
    if not observed:
        return None
    found = score_hypotheses(
        list(observed), list(observed), list(entities), seed=seed)
    allowed = [hyp for hyp in found
               if config.allows(hyp.family, hyp.n_factors)
               and hyp.family != "majority"]
    if not allowed:
        return None
    return max(allowed, key=lambda hyp: (
        hyp.train_score, -hyp.n_factors, hyp.family, hyp.detail))


def judge_expressibility(observed: list[Triple],
                         entities: list[str] | tuple[str, ...],
                         *, coverage_total: bool, conflicts: tuple[str, ...],
                         seed: int, config: SearchConfig
                         ) -> tuple[str, str, float | None]:
    """Whether the declared class can embed this observation.

    Necessary and sufficient conditions are the branches below.
    A short identity word is not an input.  The acceptance bit
    is not an input.
    """
    if conflicts:
        return UNCLASSIFIED, "observation is not a function", None
    best = _best_class_consistency(
        observed, entities, seed=seed, config=config)
    if best is None:
        return (UNCLASSIFIED, "no allowed hypothesis was constructed",
                None)
    score = float(best.train_score)
    detail = (f"{best.family} {best.detail} consistency {score:.3f}; "
              "acceptance bit not used; word scan not used")
    if not coverage_total:
        return (UNCLASSIFIED,
                "observation is not total; " + detail, score)
    if score >= TRAIN_CONSISTENCY:
        return CLASS_CONSISTENT, detail, score
    return CLASS_INEXPRESSIBLE, detail, score


def diagnose_result(result: SearchResult, observed: list[Triple],
                    entities: list[str] | tuple[str, ...],
                    *, known_relations: list[str] | tuple[str, ...] | None = None,
                    use_coverage: bool = True,
                    config: SearchConfig | None = None,
                    seed: int = 0) -> LimitDiagnosis:
    """Label the fit, then judge expressibility separately.

    ``result`` must already have been computed.  The fit label
    does not read probe triples.  Expressibility refits the
    declared class on ``observed`` and does not read
    ``result.accepted`` or the word list.  ``use_coverage``
    false skips only the insufficient-evidence fit label.
    """
    config = config or SearchConfig()
    coverage = observation_coverage(
        observed, entities, known_relations=known_relations)
    scan = residual_scan(
        list(observed), list(entities),
        max_length=WORD_LENGTH, count_definitional=False)
    n = scan.n_entities
    exact = tuple(law.text() for law in scan.laws if law.verified == n)
    fragments = tuple(
        f"{law.text()} verified={law.verified}/{n}"
        for law in scan.laws if law.verified < n)
    rows = [row for row in result.hypotheses
            if row["allowed"] and row["family"] != "majority"]
    passing = tuple((row["family"], row["detail"])
                    for row in rows
                    if _passes(row, result.majority_utility, config))
    contradicted = tuple(
        (row["family"], row["detail"])
        for row in rows
        if row["train_score"] >= TRAIN_CONSISTENCY
        and row["val_answered"] >= config.min_answered
        and row["val_conditional"] < config.min_conditional)
    leading: tuple[str, ...] = ()
    if rows:
        top = max(rows, key=_rank)
        if not _passes(top, result.majority_utility, config):
            leading = _failures(top, result.majority_utility, config)
    # The class accepts only its top-ranked hypothesis.  Another
    # hypothesis can clear the same gate and still lose that sort.
    # That disagreement is UNIDENTIFIED, not a broken mirror.
    # The mirror is broken when the class accepts and no row clears
    # the gate this module copied.
    mirror_ok = not (result.accepted and len(passing) == 0)
    if coverage.conflicts:
        status = CONTRADICTED
    elif len(passing) >= 2 or (not result.accepted and len(passing) >= 1):
        status = UNIDENTIFIED
    elif result.accepted and len(passing) == 1:
        status = SUPPORTED
    elif result.accepted:
        status = UNKNOWN
        mirror_ok = False
    elif use_coverage and not coverage.total:
        status = INSUFFICIENT_EVIDENCE
    elif contradicted:
        status = CONTRADICTED
    else:
        status = UNKNOWN
    assigned, note = _note(status, coverage_total=coverage.total)
    express, express_basis, express_score = judge_expressibility(
        list(observed), entities, coverage_total=coverage.total,
        conflicts=coverage.conflicts, seed=seed, config=config)
    return LimitDiagnosis(
        status=status,
        rule_source=RULE_SOURCE,
        discovered_rules=(),
        class_accepted=bool(result.accepted),
        class_family=result.family,
        class_detail=result.detail,
        passing=passing,
        contradicted=contradicted,
        leading_failure=leading,
        conflicts=coverage.conflicts,
        unobserved_relations=coverage.unobserved,
        n_entities=n,
        n_relations=len(coverage.relations),
        min_defined=coverage.min_defined,
        coverage_total=coverage.total,
        exact_laws=exact,
        fragment_laws=fragments,
        best_fragment_verified=scan.best_verified,
        class_posterior_gap=float(result.posterior_gap),
        confidence_assigned=assigned,
        confidence_note=note,
        gate_mirror_ok=mirror_ok,
        use_coverage=use_coverage,
        fit_rejected=not bool(result.accepted),
        expressibility=express,
        expressibility_basis=express_basis,
        max_class_consistency=express_score,
    )


def diagnose(train: list[Triple], val: list[Triple],
             entities: list[str],
             *, observed: list[Triple] | None = None,
             probe: list[Triple] | None = None,
             seed: int = 0,
             known_relations: list[str] | tuple[str, ...] | None = None,
             use_coverage: bool = True,
             config: SearchConfig | None = None
             ) -> tuple[LimitDiagnosis, SearchResult]:
    """Fit the class on train/validation, then label ``observed``.

    Probe triples are forwarded to the class scorer and are not
    read by the label.  Omitting ``observed`` uses train+validation.
    """
    config = config or SearchConfig()
    result = search_structure(
        train, val, list(probe or []), entities, config=config, seed=seed)
    if observed is None:
        observed = list(train) + list(val)
    diagnosis = diagnose_result(
        result, observed, entities, known_relations=known_relations,
        use_coverage=use_coverage, config=config, seed=seed)
    return diagnosis, result
