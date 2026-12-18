"""Hold competing hypotheses without treating a training fit as truth.

This module does not change ``search_structure``, the acceptance
gate, ``TRAIN_CONSISTENCY``, or ``discovered_rules``.  Selection
inside the declared class stays in ``representation_holdout``.
The audit records every scored hypothesis, refuses a single
winner when training-equivalent hypotheses disagree, and scores
held-out triples only after that refusal is fixed.

``SUPPORTED`` is not emitted here.  That word remains the
existing gate's procedural label.  A training consistency of
0.999 is not a reason to emit it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .evidence_trace import summarize_graph
from .graph import RelationGraph, Triple
from .limit_diagnosis import TRAIN_CONSISTENCY
from .representation_holdout import (
    fit_candidates,
    score_queries,
    select_hypothesis,
)
from .structure_search import Hypothesis, SearchConfig, score_hypotheses


UNIDENTIFIED = "UNIDENTIFIED"
CONTRADICTED = "CONTRADICTED"
INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
UNKNOWN = "UNKNOWN"
UNMEASURED = "unmeasured"
MEASURED = "measured"


@dataclass(frozen=True)
class AuditFlags:
    """Each switch drops one recorded behavior.  Scores of a fit
    that still runs do not change when the switch only hides them.
    """

    competitors: bool = True
    complexity: bool = True
    refutation: bool = True
    active_observation: bool = True
    structure_search: bool = True
    rcs: bool = True
    measure_stability: bool = False


@dataclass(frozen=True)
class HypothesisView:
    family: str
    detail: str
    complexity: int
    complexity_unit: str
    train_consistency: float | None
    train_consistency_kind: str
    train_predictive: float | None
    train_conditional: float | None
    train_coverage: float | None
    train_abstain: float | None
    heldout_consistency: float | None
    heldout_conditional: float | None
    heldout_coverage: float | None
    heldout_abstain: float | None
    generalization_gap: float | None
    contradiction_count: int | None
    support_count: int | None
    singleton_merge: bool
    memorization_without_prediction: bool
    train_equivalent: bool
    train_perfect_heldout_below_bar: bool | None

    def as_dict(self) -> dict:
        return {
            "family": self.family,
            "detail": self.detail,
            "complexity": self.complexity,
            "complexity_unit": self.complexity_unit,
            "train_consistency": self.train_consistency,
            "train_consistency_kind": self.train_consistency_kind,
            "train_predictive": self.train_predictive,
            "train_conditional": self.train_conditional,
            "train_coverage": self.train_coverage,
            "train_abstain": self.train_abstain,
            "heldout_consistency": self.heldout_consistency,
            "heldout_conditional": self.heldout_conditional,
            "heldout_coverage": self.heldout_coverage,
            "heldout_abstain": self.heldout_abstain,
            "generalization_gap": self.generalization_gap,
            "contradiction_count": self.contradiction_count,
            "support_count": self.support_count,
            "singleton_merge": self.singleton_merge,
            "memorization_without_prediction": self.memorization_without_prediction,
            "train_equivalent": self.train_equivalent,
            "train_perfect_heldout_below_bar": self.train_perfect_heldout_below_bar,
        }


@dataclass(frozen=True)
class ObservationProposal:
    subject: str
    relation: str
    predictions: tuple[tuple[str, str | None], ...]
    distinct_predictions: int
    fetched: bool = False

    def as_dict(self) -> dict:
        return {
            "subject": self.subject,
            "relation": self.relation,
            "predictions": [
                {"hypothesis": name, "prediction": value}
                for name, value in self.predictions
            ],
            "distinct_predictions": self.distinct_predictions,
            "fetched": self.fetched,
        }


@dataclass(frozen=True)
class AuditResult:
    status: str
    audit_status: str
    reason: str
    supported_emitted: bool
    commitment: str
    discovered_rules: tuple[str, ...]
    train_bar: float
    observation_conflicts: tuple[tuple[str, str], ...]
    views: tuple[HypothesisView, ...]
    train_equivalent: tuple[str, ...]
    proposals: tuple[ObservationProposal, ...]
    unexplained_train_edges: tuple[tuple[str, str, str], ...]
    candidate_disposition: str
    rank_depends_on_factor_count: bool | None
    stability_jaccard: float | None
    graph_trace: dict | None
    runtime_s: float | None

    def as_dict(self) -> dict:
        return {
            "status": self.status,
            "audit_status": self.audit_status,
            "reason": self.reason,
            "supported_emitted": self.supported_emitted,
            "commitment": self.commitment,
            "discovered_rules": list(self.discovered_rules),
            "train_bar": self.train_bar,
            "observation_conflicts": [
                {"subject": subject, "relation": relation}
                for subject, relation in self.observation_conflicts
            ],
            "views": [item.as_dict() for item in self.views],
            "train_equivalent": list(self.train_equivalent),
            "proposals": [item.as_dict() for item in self.proposals],
            "unexplained_train_edges": [
                {"subject": subject, "relation": relation, "obj": obj}
                for subject, relation, obj in self.unexplained_train_edges
            ],
            "candidate_disposition": self.candidate_disposition,
            "rank_depends_on_factor_count": self.rank_depends_on_factor_count,
            "stability_jaccard": self.stability_jaccard,
            "graph_trace": self.graph_trace,
            "runtime_s": self.runtime_s,
        }


class _Lookup:
    family = "lookup"
    detail = "train-edges"

    def __init__(self, train: list[Triple]) -> None:
        self.table: dict[tuple[str, str], str | None] = {}
        for triple in train:
            key = (triple.subject, triple.relation)
            previous = self.table.get(key, _MISSING)
            if previous is _MISSING:
                self.table[key] = triple.obj
            elif previous != triple.obj:
                self.table[key] = None

    def predict(self, subject: str, relation: str) -> str | None:
        return self.table.get((subject, relation))

    @property
    def complexity(self) -> int:
        return sum(value is not None for value in self.table.values())


_MISSING = object()


def _empty(reason: str) -> AuditResult:
    return AuditResult(
        status=UNMEASURED,
        audit_status=UNKNOWN,
        reason=reason,
        supported_emitted=False,
        commitment="withheld",
        discovered_rules=(),
        train_bar=TRAIN_CONSISTENCY,
        observation_conflicts=(),
        views=(),
        train_equivalent=(),
        proposals=(),
        unexplained_train_edges=(),
        candidate_disposition="withheld",
        rank_depends_on_factor_count=None,
        stability_jaccard=None,
        graph_trace=None,
        runtime_s=None,
    )


def _conflicts(triples: list[Triple]) -> tuple[tuple[str, str], ...]:
    seen: dict[tuple[str, str], str] = {}
    bad: list[tuple[str, str]] = []
    for triple in triples:
        key = (triple.subject, triple.relation)
        previous = seen.get(key)
        if previous is None:
            seen[key] = triple.obj
        elif previous != triple.obj and key not in bad:
            bad.append(key)
    return tuple(bad)


def _rates(predict, triples: list[Triple]) -> dict:
    if not triples:
        return {
            "consistency": None,
            "conditional": None,
            "coverage": None,
            "abstain": None,
            "contradictions": None,
            "support": None,
        }
    matches = answered = wrong = 0
    for triple in triples:
        predicted = predict(triple.subject, triple.relation)
        if predicted is None:
            continue
        answered += 1
        if predicted == triple.obj:
            matches += 1
        else:
            wrong += 1
    n = len(triples)
    return {
        "consistency": matches / n,
        "conditional": None if answered == 0 else matches / answered,
        "coverage": answered / n,
        "abstain": (n - answered) / n,
        "contradictions": wrong,
        "support": matches,
    }


def _name(family: str, detail: str) -> str:
    return f"{family}:{detail}"


def _view_from_rates(family: str, detail: str, complexity: int,
                     unit: str, train_consistency: float | None,
                     consistency_kind: str, train_rates: dict,
                     held_rates: dict, *, n_entities: int) -> HypothesisView:
    train_pred = train_rates["consistency"]
    held_pred = held_rates["consistency"]
    gap = None
    if train_pred is not None and held_pred is not None:
        gap = train_pred - held_pred
    singleton = family == "merge" and complexity == n_entities and n_entities > 0
    coverage = train_rates["coverage"]
    memorization = bool(
        singleton
        and train_consistency is not None
        and train_consistency >= TRAIN_CONSISTENCY
        and coverage == 0.0
    )
    equivalent = (
        train_consistency is not None
        and train_consistency >= TRAIN_CONSISTENCY
        and train_rates["contradictions"] == 0
    )
    below = None
    if (train_consistency is not None and held_pred is not None
            and train_consistency >= TRAIN_CONSISTENCY):
        below = held_pred < TRAIN_CONSISTENCY
    return HypothesisView(
        family=family,
        detail=detail,
        complexity=complexity,
        complexity_unit=unit,
        train_consistency=train_consistency,
        train_consistency_kind=consistency_kind,
        train_predictive=train_pred,
        train_conditional=train_rates["conditional"],
        train_coverage=coverage,
        train_abstain=train_rates["abstain"],
        heldout_consistency=held_pred,
        heldout_conditional=held_rates["conditional"],
        heldout_coverage=held_rates["coverage"],
        heldout_abstain=held_rates["abstain"],
        generalization_gap=gap,
        contradiction_count=held_rates["contradictions"],
        support_count=held_rates["support"],
        singleton_merge=singleton,
        memorization_without_prediction=memorization,
        train_equivalent=equivalent,
        train_perfect_heldout_below_bar=below,
    )


def _proposals(predictors: list[tuple[str, object]],
               entities: list[str], relations: list[str],
               observed: set[tuple[str, str]],
               limit: int = 8) -> tuple[ObservationProposal, ...]:
    ranked: list[ObservationProposal] = []
    for subject in entities:
        for relation in relations:
            if (subject, relation) in observed:
                continue
            pairs = []
            for name, predict in predictors:
                pairs.append((name, predict(subject, relation)))
            distinct = len({value for _name, value in pairs})
            if distinct <= 1:
                continue
            ranked.append(ObservationProposal(
                subject=subject,
                relation=relation,
                predictions=tuple(pairs),
                distinct_predictions=distinct,
                fetched=False,
            ))
    ranked.sort(key=lambda item: (
        -item.distinct_predictions, item.subject, item.relation))
    return tuple(ranked[:limit])


def _jaccard(left: set[str], right: set[str]) -> float | None:
    if not left and not right:
        return None
    union = left | right
    if not union:
        return None
    return len(left & right) / len(union)


def _equivalent_names(found: list[Hypothesis], train: list[Triple],
                      config: SearchConfig) -> set[str]:
    names: set[str] = set()
    for hyp in found:
        if hyp.family == "majority" or not config.allows(hyp.family, hyp.n_factors):
            continue
        rates = _rates(hyp.predict, train)
        if hyp.train_score >= TRAIN_CONSISTENCY and rates["contradictions"] == 0:
            names.add(_name(hyp.family, hyp.detail))
    return names


def audit_hypotheses(train: list[Triple], held: list[Triple],
                     entities: list[str], *, seed: int,
                     config: SearchConfig | None = None,
                     flags: AuditFlags | None = None) -> AuditResult:
    """Fit on ``train`` only.  ``held`` objects are read after proposals.

    Proposals use subject and relation keys.  They do not read
    ``held`` objects, and ``fetched`` stays false.
    """
    config = config or SearchConfig()
    flags = flags or AuditFlags()
    if len(train) < 2:
        return _empty("train has fewer than 2 triples")
    overlap = {(item.subject, item.relation, item.obj) for item in train} \
        & {(item.subject, item.relation, item.obj) for item in held}
    if overlap:
        return _empty("train and held-out share a triple")
    conflicts = _conflicts(train)
    entities = sorted(set(entities))
    relations = sorted({item.relation for item in train}
                       | {item.relation for item in held})
    observed = {(item.subject, item.relation) for item in train
                if (item.subject, item.relation) not in set(conflicts)}
    runtime = None
    found: list[Hypothesis] = []
    if flags.structure_search:
        found, _candidates, runtime, _peak, _rss = fit_candidates(
            train, held, entities, seed=seed, config=config)
    lookup = _Lookup(train)
    lookup_train = _rates(lookup.predict, train)
    lookup_held = _rates(lookup.predict, held)
    lookup_view = _view_from_rates(
        "lookup", "train-edges", lookup.complexity, "stored_edges",
        lookup_train["consistency"], "recall_on_train",
        lookup_train, lookup_held, n_entities=len(entities))
    views: list[HypothesisView] = []
    predictors: list[tuple[str, object]] = []
    if flags.structure_search:
        for hyp in found:
            if hyp.family == "majority" or not config.allows(
                    hyp.family, hyp.n_factors):
                continue
            train_rates = _rates(hyp.predict, train)
            held_rates = _rates(hyp.predict, held)
            view = _view_from_rates(
                hyp.family, hyp.detail, hyp.n_factors, "declared_factors",
                float(hyp.train_score), "declared_train_score",
                train_rates, held_rates, n_entities=len(entities))
            views.append(view)
            if view.train_equivalent:
                predictors.append((_name(hyp.family, hyp.detail), hyp.predict))
    if lookup_view.train_equivalent:
        predictors.append((_name("lookup", "train-edges"), lookup.predict))
    if flags.competitors:
        views.append(lookup_view)
    elif flags.structure_search:
        chosen = select_hypothesis(found, config) if flags.complexity \
            else _select_ignoring_factors(found, config)
        if chosen is not None:
            views = [item for item in views
                     if item.family == chosen.family
                     and item.detail == chosen.detail]
        else:
            views = []
    names = tuple(_name(item.family, item.detail)
                  for item in views if item.train_equivalent)
    proposals: tuple[ObservationProposal, ...] = ()
    if flags.active_observation and len(predictors) >= 2:
        proposals = _proposals(predictors, entities, relations, observed)
    unexplained = _unexplained(train, predictors)
    rank_split = _rank_split(views) if flags.complexity else None
    stability = None
    if flags.measure_stability and flags.structure_search:
        other = score_hypotheses(
            list(train), list(train), list(entities), seed=seed + 997)
        stability = _jaccard(
            _equivalent_names(found, train, config),
            _equivalent_names(other, train, config))
    trace = None
    if flags.rcs:
        graph = RelationGraph()
        for triple in train:
            graph.add(triple)
        trace = summarize_graph(graph)
    status, reason, commitment = _status(
        conflicts=conflicts,
        views=tuple(views),
        proposals=proposals,
        flags=flags,
        found=found,
        config=config,
    )
    disposition = "withheld"
    if unexplained:
        disposition = "withheld"
    return AuditResult(
        status=MEASURED,
        audit_status=status,
        reason=reason,
        supported_emitted=False,
        commitment=commitment,
        discovered_rules=(),
        train_bar=TRAIN_CONSISTENCY,
        observation_conflicts=conflicts,
        views=tuple(views),
        train_equivalent=names,
        proposals=proposals,
        unexplained_train_edges=unexplained,
        candidate_disposition=disposition,
        rank_depends_on_factor_count=rank_split,
        stability_jaccard=stability,
        graph_trace=trace,
        runtime_s=runtime,
    )


def _select_ignoring_factors(found: list[Hypothesis],
                             config: SearchConfig) -> Hypothesis | None:
    allowed = [hyp for hyp in found
               if config.allows(hyp.family, hyp.n_factors)
               and hyp.family != "majority"]
    if not allowed:
        return None
    return max(allowed, key=lambda hyp: (
        hyp.train_score, hyp.family, hyp.detail))


def _unexplained(train: list[Triple],
                 predictors: list[tuple[str, object]]
                 ) -> tuple[tuple[str, str, str], ...]:
    if not predictors:
        return tuple((item.subject, item.relation, item.obj) for item in train)
    missed = []
    for triple in train:
        predicted = [
            predict(triple.subject, triple.relation)
            for _name, predict in predictors
        ]
        if not any(value == triple.obj for value in predicted):
            missed.append((triple.subject, triple.relation, triple.obj))
    return tuple(missed)


def _rank_split(views: list[HypothesisView]) -> bool | None:
    """True when fewer factors changes the training-score winner.

    The score-only key breaks remaining ties by family and detail.
    The legacy key inserts ``-complexity`` before that tie-break.
    Equal factor counts do not count as a change.
    """
    clearing = [item for item in views
                if item.family != "lookup" and item.train_equivalent]
    if len(clearing) < 2:
        return None
    by_score = max(clearing, key=lambda item: (
        item.train_consistency or 0.0, item.family, item.detail))
    by_factors = max(clearing, key=lambda item: (
        item.train_consistency or 0.0, -item.complexity, item.family, item.detail))
    return (by_score.family, by_score.detail) != (
        by_factors.family, by_factors.detail)


def _status(*, conflicts: tuple[tuple[str, str], ...],
            views: tuple[HypothesisView, ...],
            proposals: tuple[ObservationProposal, ...],
            flags: AuditFlags,
            found: list[Hypothesis],
            config: SearchConfig) -> tuple[str, str, str]:
    if conflicts:
        return (CONTRADICTED,
                "one subject and relation has two objects in train",
                "withheld")
    equivalent = [item for item in views if item.train_equivalent]
    if flags.competitors and len(equivalent) >= 2 and proposals:
        return (UNIDENTIFIED,
                "training-equivalent hypotheses disagree on an unobserved pair",
                "withheld")
    if flags.competitors and len(equivalent) >= 2:
        return (UNIDENTIFIED,
                "training-equivalent hypotheses are not separated by unused pairs",
                "withheld")
    if not flags.competitors and flags.structure_search:
        chosen = select_hypothesis(found, config) if flags.complexity \
            else _select_ignoring_factors(found, config)
        if chosen is None:
            return UNKNOWN, "no allowed hypothesis was constructed", "withheld"
        matched = [item for item in views
                   if item.family == chosen.family and item.detail == chosen.detail]
        if (flags.refutation and matched
                and (matched[0].contradiction_count or 0) > 0):
            return (CONTRADICTED,
                    "the forced training winner predicted a held-out object incorrectly",
                    "forced_single")
        return (INSUFFICIENT_EVIDENCE,
                "a single class hypothesis was forced from training scores",
                "forced_single")
    if flags.refutation:
        contradicted = [item for item in equivalent
                        if (item.contradiction_count or 0) > 0]
        if len(equivalent) == 1 and contradicted:
            return (CONTRADICTED,
                    "the only training-equivalent hypothesis missed a held-out object",
                    "withheld")
    class_equivalent = [item for item in equivalent if item.family != "lookup"]
    if not class_equivalent:
        return (UNKNOWN,
                "no declared hypothesis cleared the existing training bar without a training miss",
                "withheld")
    return (INSUFFICIENT_EVIDENCE,
            "training fit is not a held-out result",
            "withheld")


def ablation_on_split(train: list[Triple], held: list[Triple],
                      entities: list[str], *, seed: int) -> dict:
    """One split, each flag off in turn.  Does not retune the bar."""
    base = audit_hypotheses(train, held, entities, seed=seed)
    toggles = {
        "competitors": "competitors",
        "complexity": "complexity",
        "refutation": "refutation",
        "active_observation": "active_observation",
        "structure_search": "structure_search",
        "rcs": "rcs",
    }
    rows = []
    for label, field_name in toggles.items():
        flags = replace(AuditFlags(), **{field_name: False})
        other = audit_hypotheses(
            train, held, entities, seed=seed, flags=flags)
        rows.append({
            "disabled": label,
            "audit_status": other.audit_status,
            "status_changed": other.audit_status != base.audit_status,
            "commitment": other.commitment,
            "proposal_count": len(other.proposals),
            "view_count": len(other.views),
            "discovered_rules": list(other.discovered_rules),
            "graph_trace_present": other.graph_trace is not None,
        })
    return {
        "baseline_status": base.audit_status,
        "baseline_commitment": base.commitment,
        "discovered_rules": list(base.discovered_rules),
        "rows": rows,
    }
