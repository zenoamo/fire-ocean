"""Propose queries that split hypotheses, then observe in a synthetic world.

Candidate search reads training keys and hypothesis predictions.
It does not read held-out objects and it does not read the oracle.
The oracle is used only by ``execute``, after predictions are frozen.

Scores are counts of disagreeing pairs. They are not information
gains. This layer does not emit ``SUPPORTED`` and does not write
``discovered_rules``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .graph import Triple
from .hypothesis_audit import audit_hypotheses
from .limit_diagnosis import TRAIN_CONSISTENCY, WORD_LENGTH
from .prediction_ledger import MODEL_VERSION, PredictionLedger
from .representation_holdout import score_queries
from .structure_search import Hypothesis, SearchConfig, score_hypotheses


INSUFFICIENT_OBSERVATIONS = "INSUFFICIENT_OBSERVATIONS"
OBSERVATION_EQUIVALENT = "OBSERVATION_EQUIVALENT"
PREDICTION_EQUIVALENT = "PREDICTION_EQUIVALENT"
HYPOTHESIS_CLASS_LIMITATION = "HYPOTHESIS_CLASS_LIMITATION"
NO_DISCRIMINATING_QUERY_FOUND = "NO_DISCRIMINATING_QUERY_FOUND"
COMPUTATION_LIMIT = "COMPUTATION_LIMIT"
UNKNOWN_IDENTIFIABILITY = "UNKNOWN_IDENTIFIABILITY"

PROPOSED = "PROPOSED"
APPROVED = "APPROVED"
EXECUTED = "EXECUTED"
FAILED = "FAILED"
CANCELLED = "CANCELLED"
UNAVAILABLE = "UNAVAILABLE"

MATCH = "MATCH"
MISMATCH = "MISMATCH"
NOT_APPLICABLE = "NOT_APPLICABLE"
INSUFFICIENT_OBSERVATION = "INSUFFICIENT_OBSERVATION"
UNEVALUABLE = "UNEVALUABLE"

MAX_EXAMINE = 256
SCORE_KIND = "deterministic_pair_separation"


@dataclass(frozen=True)
class IdentificationFlags:
    active_identification: bool = True
    pair_comparison: bool = True
    candidate_ranking: bool = True
    prediction_freezing: bool = True
    observation_execution: bool = True
    evidence_reevaluation: bool = True


class SyntheticOracle:
    """Answers from a supplied triple list. Source is always synthetic."""

    source = "synthetic"

    def __init__(self, triples: list[Triple]) -> None:
        self._values: dict[tuple[str, str], str | None] = {}
        for triple in triples:
            key = (triple.subject, triple.relation)
            previous = self._values.get(key, _MISSING)
            if previous is _MISSING:
                self._values[key] = triple.obj
            elif previous != triple.obj:
                self._values[key] = None

    def execute(self, subject: str, relation: str) -> tuple[str, str | None]:
        key = (subject, relation)
        if key not in self._values:
            return UNAVAILABLE, None
        value = self._values[key]
        if value is None:
            return FAILED, None
        return EXECUTED, value


_MISSING = object()


class _Lookup:
    def __init__(self, train: list[Triple]) -> None:
        self.table: dict[tuple[str, str], str | None] = {}
        for triple in train:
            key = (triple.subject, triple.relation)
            previous = self.table.get(key, _MISSING)
            if previous is _MISSING:
                self.table[key] = triple.obj
            elif previous != triple.obj:
                self.table[key] = None
        self.complexity = sum(value is not None for value in self.table.values())

    def predict(self, subject: str, relation: str) -> str | None:
        return self.table.get((subject, relation))


def training_hash(triples: list[Triple]) -> str:
    payload = repr(tuple(sorted(
        (item.subject, item.relation, item.obj) for item in triples)))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def search_discriminating_queries(
    predictors: list[tuple[str, object]],
    entities: list[str],
    relations: list[str],
    observed: set[tuple[str, str]],
    *,
    limit: int = MAX_EXAMINE,
) -> tuple[list[dict], bool]:
    """Return queries whose predictions differ. Does not read outcomes."""
    found: list[dict] = []
    examined = 0
    truncated = False
    for subject in entities:
        for relation in relations:
            if (subject, relation) in observed:
                continue
            examined += 1
            if examined > limit:
                truncated = True
                return found, truncated
            predictions = tuple(
                (name, predict(subject, relation))
                for name, predict in predictors)
            distinct = len({value for _name, value in predictions})
            if distinct <= 1:
                continue
            pairs = []
            for index, (left, left_value) in enumerate(predictions):
                for right, right_value in predictions[index + 1:]:
                    if left_value != right_value:
                        pairs.append((left, right))
            found.append({
                "subject": subject,
                "relation": relation,
                "predictions": predictions,
                "distinct_predictions": distinct,
                "separated_pairs": tuple(pairs),
                "pair_count": len(pairs),
            })
    return found, truncated


def _rank(candidates: list[dict], *, ranked: bool) -> list[dict]:
    if ranked:
        ordered = sorted(candidates, key=lambda item: (
            -item["pair_count"],
            -item["distinct_predictions"],
            item["subject"],
            item["relation"],
        ))
    else:
        ordered = sorted(candidates, key=lambda item: (
            item["subject"], item["relation"]))
    for index, item in enumerate(ordered, start=1):
        item["priority"] = index
        item["score_kind"] = SCORE_KIND
        item["observation_cost"] = 1
        item["rank_reason"] = (
            f"separates {item['pair_count']} training-equivalent pairs; "
            f"{item['distinct_predictions']} distinct predictions; cost 1"
        )
    return ordered


def _codes(*, n_observed: int, n_grid: int, equivalent: int,
           declared_clearing: int, best_declared: float | None,
           observation_disagreements: int,
           unused: int, discriminating: int, truncated: bool) -> list[dict]:
    findings = []
    if n_grid == 0 or n_observed < 2 or (n_grid and n_observed / n_grid < 0.5):
        findings.append({
            "code": INSUFFICIENT_OBSERVATIONS,
            "evidence": {
                "observed_pairs": n_observed,
                "grid_pairs": n_grid,
                "fraction": None if n_grid == 0 else n_observed / n_grid,
            },
        })
    if equivalent >= 2 and observation_disagreements == 0:
        findings.append({
            "code": OBSERVATION_EQUIVALENT,
            "evidence": {
                "training_equivalent": equivalent,
                "observation_disagreements": observation_disagreements,
            },
        })
    if equivalent >= 2 and unused > 0 and discriminating == 0:
        findings.append({
            "code": PREDICTION_EQUIVALENT,
            "evidence": {
                "unused_pairs": unused,
                "discriminating_queries": discriminating,
            },
        })
    if declared_clearing == 0:
        findings.append({
            "code": HYPOTHESIS_CLASS_LIMITATION,
            "evidence": {
                "best_declared_train_consistency": best_declared,
                "bar": TRAIN_CONSISTENCY,
                "note": "no declared hypothesis cleared the existing bar on this train slice; this is not a proof that the class cannot express the world",
            },
        })
    if discriminating == 0:
        findings.append({
            "code": NO_DISCRIMINATING_QUERY_FOUND,
            "evidence": {
                "unused_pairs": unused,
                "examined_cap": MAX_EXAMINE,
            },
        })
    if truncated:
        findings.append({
            "code": COMPUTATION_LIMIT,
            "evidence": {"examined_cap": MAX_EXAMINE},
        })
    if not findings:
        findings.append({
            "code": UNKNOWN_IDENTIFIABILITY,
            "evidence": {
                "training_equivalent": equivalent,
                "observation_disagreements": observation_disagreements,
                "unused_pairs": unused,
                "discriminating_queries": discriminating,
                "note": "no named code matched these counts",
            },
        })
    return findings


def run_identification(
    train: list[Triple],
    entities: list[str],
    *,
    seed: int,
    experiment_id: str,
    oracle: SyntheticOracle | None = None,
    held: list[Triple] | None = None,
    execute_limit: int = 4,
    flags: IdentificationFlags | None = None,
    config: SearchConfig | None = None,
    ledger: PredictionLedger | None = None,
) -> dict:
    """Fit on ``train``. Rank queries. Freeze predictions. Then maybe observe.

    ``held`` is scored after ranking and is not passed to the search.
    ``oracle`` is not passed to the search. A missing oracle cannot
    mark a query executed.
    """
    flags = flags or IdentificationFlags()
    held = list(held or [])
    config = config or SearchConfig()
    ledger = ledger or PredictionLedger()
    if WORD_LENGTH != 3 or TRAIN_CONSISTENCY != 0.999:
        raise RuntimeError("frozen evaluation constants changed")
    overlap = {(item.subject, item.relation, item.obj) for item in train} \
        & {(item.subject, item.relation, item.obj) for item in held}
    if overlap or len(train) < 2:
        return {
            "status": "unmeasured",
            "reason": "train is too small or overlaps held-out",
            "discovered_rules": [],
            "supported_emitted": False,
            "experiment_id": experiment_id,
        }
    audit = audit_hypotheses(train, held, entities, seed=seed, config=config)
    found = score_hypotheses(list(train), list(train), list(entities), seed=seed)
    lookup = _Lookup(train)
    predictors: list[tuple[str, object, Hypothesis | _Lookup]] = []
    for hyp in found:
        if hyp.family == "majority" or not config.allows(hyp.family, hyp.n_factors):
            continue
        trained = score_queries(hyp.predict, train)
        if hyp.train_score >= TRAIN_CONSISTENCY and trained.matches == trained.answered:
            predictors.append((f"{hyp.family}:{hyp.detail}", hyp.predict, hyp))
    lookup_train = score_queries(lookup.predict, train)
    if (lookup_train.n and lookup_train.consistency is not None
            and lookup_train.consistency >= TRAIN_CONSISTENCY
            and lookup_train.matches == lookup_train.answered):
        predictors.append(("lookup:train-edges", lookup.predict, lookup))
    entities = sorted(set(entities))
    relations = sorted({item.relation for item in train})
    observed = {(item.subject, item.relation) for item in train}
    data_hash = training_hash(train)
    raw: list[dict] = []
    truncated = False
    if flags.active_identification and len(predictors) >= 2:
        raw, truncated = search_discriminating_queries(
            [(name, predict) for name, predict, _obj in predictors],
            entities, relations, observed)
        raw = _rank(raw, ranked=flags.candidate_ranking)
    declared = [hyp for hyp in found
                if hyp.family != "majority" and config.allows(hyp.family, hyp.n_factors)]
    clearing = [hyp for hyp in declared if hyp.train_score >= TRAIN_CONSISTENCY]
    best = max((hyp.train_score for hyp in declared), default=None)
    observation_disagreements = 0
    for left_index, (_left_name, left_predict, _left) in enumerate(predictors):
        for _right_name, right_predict, _right in predictors[left_index + 1:]:
            for subject, relation in observed:
                left_value = left_predict(subject, relation)
                right_value = right_predict(subject, relation)
                if _observation_conflict(left_value, right_value, _object_at(train, subject, relation)):
                    observation_disagreements += 1
                    break
    findings = _codes(
        n_observed=len(observed),
        n_grid=len(entities) * len(relations),
        equivalent=len(predictors),
        declared_clearing=len(clearing),
        best_declared=best,
        observation_disagreements=observation_disagreements,
        unused=max(0, len(entities) * len(relations) - len(observed)),
        discriminating=len(raw),
        truncated=truncated,
    ) if flags.active_identification else []
    pairs = _pairs(predictors, train, held, raw) if flags.pair_comparison else []
    candidates = []
    seen_keys: set[tuple[str, str]] = set()
    repeated = 0
    for item in raw:
        key = (item["subject"], item["relation"])
        duplicate = key in observed or key in seen_keys
        if duplicate:
            repeated += 1
        seen_keys.add(key)
        candidate_id = f"q:{item['subject']}:{item['relation']}"
        record = {
            "candidate_id": candidate_id,
            "pairs": [
                {"hypothesis_id_a": left, "hypothesis_id_b": right}
                for left, right in item["separated_pairs"]
            ],
            "conditions": {"subject": item["subject"], "relation": item["relation"]},
            "predictions": [
                {"hypothesis_id": name, "prediction": value}
                for name, value in item["predictions"]
            ],
            "prediction_difference": item["distinct_predictions"] > 1,
            "expected_effect": item["rank_reason"],
            "search_cost": 1,
            "feasible": True,
            "priority": item["priority"],
            "reason": item["rank_reason"],
            "score_kind": SCORE_KIND,
            "state": PROPOSED,
            "duplicate": duplicate,
            "outcome": None,
            "source": None,
            "prediction_ids": [],
        }
        if flags.prediction_freezing:
            for name, value in item["predictions"]:
                record["prediction_ids"].append(ledger.freeze(
                    experiment_id=experiment_id,
                    candidate_id=candidate_id,
                    hypothesis_id=name,
                    predicted_outcome=value,
                    hypothesis_version=f"{name}@{data_hash[:12]}",
                    training_data_hash=data_hash,
                    observation_conditions=record["conditions"],
                    random_seed=seed,
                ))
        candidates.append(record)
    executed = failed = 0
    if flags.observation_execution:
        batch = [item for item in candidates if not item["duplicate"]][:execute_limit]
        for item in batch:
            if not flags.prediction_freezing:
                item["state"] = CANCELLED
                item["reason"] = "predictions were not frozen"
                continue
            if oracle is None:
                item["state"] = UNAVAILABLE
                continue
            item["state"] = APPROVED
            state, value = oracle.execute(
                item["conditions"]["subject"], item["conditions"]["relation"])
            item["state"] = state
            item["outcome"] = value
            item["source"] = oracle.source
            if state == EXECUTED:
                executed += 1
            elif state == FAILED:
                failed += 1
    comparisons = []
    history = []
    separated_once = None
    separated_twice = None
    if flags.evidence_reevaluation:
        comparisons, history = _reevaluate(candidates, ledger, audit.audit_status)
        separated_once, separated_twice = _separation(comparisons)
    identifiable_pairs = sum(1 for pair in pairs if pair["identifiable"])
    return {
        "status": "measured",
        "experiment_id": experiment_id,
        "seed": seed,
        "model_version": MODEL_VERSION,
        "train_bar": TRAIN_CONSISTENCY,
        "word_length": WORD_LENGTH,
        "discovered_rules": [],
        "supported_emitted": False,
        "audit_status": audit.audit_status,
        "identifiability": findings,
        "pairs": pairs,
        "candidates": candidates,
        "comparisons": comparisons,
        "state_history": history,
        "metrics": {
            "proposed_query_count": len(candidates),
            "executed_query_count": executed,
            "failed_query_count": failed,
            "discriminating_query_count": len(candidates),
            "hypothesis_pair_separation_rate": (
                None if separated_twice is None or identifiable_pairs == 0
                else separated_twice / identifiable_pairs
            ),
            "prediction_accuracy": _accuracy(comparisons),
            "prediction_coverage": _coverage(comparisons),
            "observation_cost": executed,
            "identifiability_improvement": separated_twice,
            "identifiability_improvement_once": separated_once,
            "repeated_observation_rate": (
                None if not candidates else repeated / len(candidates)
            ),
            "unsupported_acceptance_count": sum(
                1 for item in history if item["after_state"] == "SUPPORTED"),
            "score_kind": SCORE_KIND,
        },
        "ledger_size": len(ledger.records),
        "frozen_predictions": [dict(item) for item in ledger.records],
    }


def _object_at(train: list[Triple], subject: str, relation: str) -> str | None:
    for item in train:
        if item.subject == subject and item.relation == relation:
            return item.obj
    return None


def _observation_conflict(left: str | None, right: str | None, obj: str | None) -> bool:
    """True when a stated prediction misses the training object."""
    if left is not None and left != obj:
        return True
    if right is not None and right != obj:
        return True
    if left is not None and right is not None and left != right:
        return True
    return False


def duplicate_attempt(candidate: dict) -> dict:
    """A second execution is cancelled. The first record is not edited."""
    return {
        "candidate_id": candidate["candidate_id"],
        "state": CANCELLED,
        "duplicate": True,
        "outcome": None,
        "source": None,
        "reason": "this subject and relation was already executed",
    }


def _pairs(predictors, train: list[Triple], held: list[Triple],
           queries: list[dict]) -> list[dict]:
    """Held-out scores are attached after the query list exists.

    They are not an input to ``queries``.
    """
    profile = {}
    for name, predict, obj in predictors:
        if isinstance(obj, Hypothesis):
            consistency = float(obj.train_score)
            complexity = obj.n_factors
        else:
            trained = score_queries(predict, train)
            consistency = trained.consistency
            complexity = obj.complexity
        held_score = score_queries(predict, held)
        profile[name] = {
            "train": consistency,
            "held": held_score.consistency,
            "complexity": complexity,
            "predict": predict,
        }
    observed = {(item.subject, item.relation): item.obj for item in train}
    rows = []
    names = list(profile)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            agree = disagree = 0
            for key, obj in observed.items():
                left_value = profile[left]["predict"](*key)
                right_value = profile[right]["predict"](*key)
                if _observation_conflict(left_value, right_value, obj):
                    disagree += 1
                else:
                    agree += 1
            split = [
                item["candidate_id"] if "candidate_id" in item else
                f"q:{item['subject']}:{item['relation']}"
                for item in queries
                if (left, right) in item["separated_pairs"]
                or (right, left) in item["separated_pairs"]
            ]
            rows.append({
                "hypothesis_id_a": left,
                "hypothesis_id_b": right,
                "training_consistency_a": profile[left]["train"],
                "training_consistency_b": profile[right]["train"],
                "held_out_consistency_a": profile[left]["held"],
                "held_out_consistency_b": profile[right]["held"],
                "complexity_a": profile[left]["complexity"],
                "complexity_b": profile[right]["complexity"],
                "agreement_on_observations": agree,
                "disagreement_on_observations": disagree,
                "disagreement_on_candidate_queries": len(split),
                "identifiable": len(split) > 0,
                "evidence_references": split[:8],
            })
    return rows


def _reevaluate(candidates: list[dict], ledger: PredictionLedger,
                before: str) -> tuple[list[dict], list[dict]]:
    comparisons = []
    by_hypothesis: dict[str, list[str]] = {}
    for candidate in candidates:
        if candidate["state"] != EXECUTED:
            for hypothesis_id in _hypothesis_ids(candidate):
                kind = (INSUFFICIENT_OBSERVATION
                        if candidate["state"] in {PROPOSED, APPROVED, CANCELLED}
                        else UNEVALUABLE)
                if candidate["state"] in {FAILED, UNAVAILABLE}:
                    kind = INSUFFICIENT_OBSERVATION
                comparisons.append({
                    "candidate_id": candidate["candidate_id"],
                    "hypothesis_id": hypothesis_id,
                    "verdict": kind,
                    "predicted": _frozen_outcome(
                        ledger, candidate, hypothesis_id),
                    "observed": None,
                })
            continue
        for hypothesis_id in _hypothesis_ids(candidate):
            predicted = _frozen_outcome(ledger, candidate, hypothesis_id)
            if predicted is None and not _has_frozen(ledger, candidate, hypothesis_id):
                verdict = UNEVALUABLE
            elif predicted is None:
                verdict = NOT_APPLICABLE
            elif predicted == candidate["outcome"]:
                verdict = MATCH
            else:
                verdict = MISMATCH
            comparisons.append({
                "candidate_id": candidate["candidate_id"],
                "hypothesis_id": hypothesis_id,
                "verdict": verdict,
                "predicted": predicted,
                "observed": candidate["outcome"],
            })
            by_hypothesis.setdefault(hypothesis_id, []).append(verdict)
    after = before
    reason = "no executed observation changed acceptance"
    if any(verdict == MISMATCH for verdict in
           (item["verdict"] for item in comparisons)):
        reason = "a frozen prediction mismatched; acceptance is still withheld"
    history = [{
        "before_state": before,
        "after_state": after,
        "reason": reason,
        "evidence": list(dict.fromkeys(
            item["candidate_id"] for item in comparisons
            if item["verdict"] in {MATCH, MISMATCH})),
        "model_version": MODEL_VERSION,
    }]
    if after == "SUPPORTED":
        raise RuntimeError("this layer must not emit SUPPORTED")
    return comparisons, history


def _hypothesis_ids(candidate: dict) -> list[str]:
    return [item["hypothesis_id"] for item in candidate["predictions"]]


def _has_frozen(ledger: PredictionLedger, candidate: dict,
                hypothesis_id: str) -> bool:
    return _frozen_outcome(ledger, candidate, hypothesis_id) is not None or any(
        ledger.get(prediction_id)["hypothesis_id"] == hypothesis_id
        and ledger.get(prediction_id)["predicted_outcome"] is None
        for prediction_id in candidate["prediction_ids"]
    )


def _frozen_outcome(ledger: PredictionLedger, candidate: dict,
                    hypothesis_id: str) -> str | None:
    for prediction_id in candidate["prediction_ids"]:
        record = ledger.get(prediction_id)
        if record["hypothesis_id"] == hypothesis_id:
            return record["predicted_outcome"]
    return None


def _separation(comparisons: list[dict]) -> tuple[int, int]:
    """Pairs resolved when both sides predicted a value.

    Abstention is not a mismatch. A query separates a pair when
    exactly one side matches. It is reproduced only when the same
    side matches on at least two executed queries.
    """
    by_query: dict[str, dict[str, str]] = {}
    for item in comparisons:
        if item["verdict"] not in {MATCH, MISMATCH}:
            continue
        by_query.setdefault(item["candidate_id"], {})[item["hypothesis_id"]] = item["verdict"]
    winners: dict[tuple[str, str], list[str]] = {}
    for verdicts in by_query.values():
        names = sorted(verdicts)
        for index, left in enumerate(names):
            for right in names[index + 1:]:
                sides = {verdicts[left], verdicts[right]}
                if sides != {MATCH, MISMATCH}:
                    continue
                winner = left if verdicts[left] == MATCH else right
                winners.setdefault((left, right), []).append(winner)
    once = len(winners)
    twice = sum(
        1 for names in winners.values()
        if any(names.count(name) >= 2 for name in set(names))
    )
    return once, twice


def _accuracy(comparisons: list[dict]) -> float | None:
    decided = [item for item in comparisons if item["verdict"] in {MATCH, MISMATCH}]
    if not decided:
        return None
    return sum(item["verdict"] == MATCH for item in decided) / len(decided)


def _coverage(comparisons: list[dict]) -> float | None:
    executed = [item for item in comparisons
                if item["verdict"] in {MATCH, MISMATCH, NOT_APPLICABLE}]
    if not executed:
        return None
    answered = sum(item["verdict"] in {MATCH, MISMATCH} for item in executed)
    return answered / len(executed)
