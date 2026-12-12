"""Relational memory over real prose, without using gold labels as input.

Train, validation, and test passages are disjoint.  Observations
are the prose extractor's output on the training text only.  Gold
triples are used after prediction, as a score, and are not inserted
into the memory.  A query is a subject and a relation; the object
is what has to be predicted.

On these passages the test topics do not occur in the training
text, so a memory of observed triples abstains.  A per-relation
majority baseline still guesses.  Abstaining is the better policy
on the declared utility (correct minus wrong), and it is not
evidence that relational structure transferred to unseen topics.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .graph import Triple
from .prose_extract import extract_prose
from .real_prose import REAL_PROSE_CASES, REAL_PROSE_HELDOUT


def _norm(term: str) -> str:
    term = term.strip().lower()
    term = re.sub(r"^(?:a|an|the)\s+", "", term)
    return re.sub(r"\s+", " ", term)


def _match(predicted: str, gold: str) -> bool:
    left, right = _norm(predicted), _norm(gold)
    if not left or not right:
        return False
    return left == right or left in right or right in left


@dataclass
class Memory:
    by_pair: dict[tuple[str, str], Counter]
    by_relation: dict[str, Counter]
    n_observations: int

    def predict(self, subject: str, relation: str,
                min_support: int) -> str | None:
        counter = self.by_pair.get((subject, relation))
        if not counter or sum(counter.values()) < min_support:
            return None
        ranked = counter.most_common()
        if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
            return None
        return ranked[0][0]

    def majority(self, relation: str) -> str | None:
        counter = self.by_relation.get(relation)
        if not counter:
            return None
        ranked = counter.most_common()
        if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
            return None
        return ranked[0][0]


def memory_from_text(cases) -> Memory:
    """Extract triples from passage text.  Gold is not read."""
    by_pair: dict[tuple[str, str], Counter] = defaultdict(Counter)
    by_relation: dict[str, Counter] = defaultdict(Counter)
    n = 0
    for case in cases:
        for triple in extract_prose(case.text, topic=case.topic):
            by_pair[(triple.subject, triple.relation)][triple.obj] += 1
            by_relation[triple.relation][triple.obj] += 1
            n += 1
    return Memory(dict(by_pair), dict(by_relation), n)


def _queries_from_extraction(cases) -> list[Triple]:
    """Queries whose existence comes from the extractor.

    The object on the returned triple is the extractor's object,
    kept so a scorer can compare predictions to it.  Predictors
    in this module take only subject and relation.
    """
    queries = []
    for case in cases:
        queries.extend(extract_prose(case.text, topic=case.topic))
    return queries


def _gold(cases) -> list[Triple]:
    gold = []
    for case in cases:
        gold.extend(case.gold)
    return gold


def _utility(predictions: list[str | None], golds: list[str]) -> dict:
    correct = wrong = abstain = 0
    unsupported = []
    for pred, gold in zip(predictions, golds):
        if pred is None:
            abstain += 1
            continue
        if _match(pred, gold):
            correct += 1
        else:
            wrong += 1
            unsupported.append(pred)
    n = len(golds)
    answered = correct + wrong
    return {
        "n": float(n),
        "correct": float(correct),
        "wrong": float(wrong),
        "abstain": float(abstain),
        "abstain_rate": abstain / n if n else 1.0,
        "accuracy": correct / n if n else 0.0,
        "conditional": correct / answered if answered else 0.0,
        "coverage": answered / n if n else 0.0,
        "utility": (correct - wrong) / n if n else 0.0,
        "unsupported": float(len(unsupported)),
    }


def _score_gold(memory: Memory, cases, min_support: int,
                kind: str) -> dict:
    gold = _gold(cases)
    if kind == "memory":
        preds = [memory.predict(t.subject, t.relation, min_support)
                 for t in gold]
    elif kind == "majority":
        preds = [memory.majority(t.relation) for t in gold]
    else:
        raise ValueError(kind)
    return _utility(preds, [t.obj for t in gold])


def _score_extracted(memory: Memory, cases, min_support: int,
                     kind: str) -> dict:
    queries = _queries_from_extraction(cases)
    if kind == "memory":
        preds = [memory.predict(t.subject, t.relation, min_support)
                 for t in queries]
    else:
        preds = [memory.majority(t.relation) for t in queries]
    # Agreement with the extractor is not correctness.  Gold
    # matches are counted separately, leniently, and a prediction
    # with no gold triple for that subject and relation is
    # unsupported.
    gold_index: dict[tuple[str, str], list[str]] = defaultdict(list)
    for triple in _gold(cases):
        gold_index[(triple.subject, triple.relation)].append(triple.obj)
    correct = wrong = abstain = unsupported = 0
    for pred, query in zip(preds, queries):
        if pred is None:
            abstain += 1
            continue
        targets = gold_index.get((query.subject, query.relation), [])
        if any(_match(pred, target) for target in targets):
            correct += 1
        else:
            wrong += 1
            unsupported += 1
    n = len(queries)
    answered = correct + wrong
    return {
        "n": float(n),
        "correct": float(correct),
        "wrong": float(wrong),
        "abstain": float(abstain),
        "abstain_rate": abstain / n if n else 1.0,
        "accuracy": correct / n if n else 0.0,
        "conditional": correct / answered if answered else 0.0,
        "coverage": answered / n if n else 0.0,
        "utility": (correct - wrong) / n if n else 0.0,
        "unsupported": float(unsupported),
    }


def run_text_transfer() -> dict[str, dict[str, float]]:
    """Fixed passage split.  The test passages are the held-out set.

    ``min_support`` is chosen on the validation passages by utility.
    A tie prefers the larger support threshold, which abstains more.
    """
    train_cases = REAL_PROSE_CASES[:5]
    val_cases = REAL_PROSE_CASES[5:]
    test_cases = REAL_PROSE_HELDOUT
    memory = memory_from_text(train_cases)
    train_subjects = {subj for subj, _rel in memory.by_pair}
    test_subjects = {case.topic for case in test_cases}
    # Also subjects the extractor actually produced on the test text.
    extracted_test_subjects = {
        t.subject for t in _queries_from_extraction(test_cases)}
    overlap = train_subjects & (test_subjects | extracted_test_subjects)

    def choose(min_support: int) -> float:
        return _score_gold(memory, val_cases, min_support, "memory")[
            "utility"]

    utilities = {k: choose(k) for k in (1, 2)}
    # Tie: abstain more.
    chosen = max(utilities, key=lambda k: (utilities[k], k))
    memorized = _score_extracted(memory, train_cases, 1, "memory")
    return {
        "split": {
            "n_train": float(len(train_cases)),
            "n_val": float(len(val_cases)),
            "n_test": float(len(test_cases)),
            "n_observations": float(memory.n_observations),
            "min_support": float(chosen),
            "subject_overlap": float(len(overlap)),
        },
        "val_support_1": {"utility": utilities[1]},
        "val_support_2": {"utility": utilities[2]},
        "memorize_train_extractions": memorized,
        "test_memory_gold": _score_gold(
            memory, test_cases, chosen, "memory"),
        "test_majority_gold": _score_gold(
            memory, test_cases, chosen, "majority"),
        "test_memory_extracted": _score_extracted(
            memory, test_cases, chosen, "memory"),
        "test_majority_extracted": _score_extracted(
            memory, test_cases, chosen, "majority"),
    }
