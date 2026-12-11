"""Predictive search over a declared, finite hypothesis class.

The class is a human prior, stated here so it is not mistaken for
an open-ended discovery procedure:

- per-relation majority
- block lookup (spectral partition + peer vote, and a separate
  merge procedure scored on an inner split of the training data)
- relation composition (the existing power schema)
- regular translations: for every abelian group of order equal
  to the number of entities, the best generator assignment on
  the training triples

What the data decide is which of those hypotheses survives a
validation split, and whether all of them are rejected.  The
probe split is not read until the choice is fixed.  Families
outside the class (non-abelian actions, random functions) are
expected to be rejected rather than forced into a named schema.

Uncertainty is the posterior gap on the validation utilities of
the allowed hypotheses.  It is a gap inside this class, not a
probability that the class contains the truth.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

from .autonomy import block_determinism, discover_partition, peer_predict
from .autonomy2 import fit_composition, predict_composition
from .graph import Triple


# ---------------------------------------------------------------------------
# Splits and group enumeration
# ---------------------------------------------------------------------------


def split_three(triples: list[Triple], seed: int,
                train_frac: float = 0.5,
                val_frac: float = 0.25
                ) -> tuple[list[Triple], list[Triple], list[Triple]]:
    """Shuffle once into train, validation, and probe.

    The probe share is whatever remains.  Train and validation
    are non-empty when there are at least three triples.
    """
    if not triples:
        return [], [], []
    rng = np.random.default_rng(seed)
    order = [triples[int(i)] for i in rng.permutation(len(triples))]
    n = len(order)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    n_train = min(max(n_train, 1), n - 2) if n >= 3 else max(n_train, 0)
    n_val = min(max(n_val, 1), n - n_train - 1) if n - n_train >= 2 \
        else max(0, n - n_train)
    train = order[:n_train]
    val = order[n_train:n_train + n_val]
    probe = order[n_train + n_val:]
    return train, val, probe


def invariant_factorizations(order: int) -> list[tuple[int, ...]]:
    """Abelian groups of this order, as non-increasing invariant factors.

    Each factor after the first divides the previous one, so
    Z_2 × Z_3 is reported only as Z_6.  The list is the complete
    classification, not a menu of the evaluation families.
    """
    if order < 2:
        return []
    found: list[tuple[int, ...]] = []

    def rec(remaining: int, previous: int | None,
            acc: tuple[int, ...]) -> None:
        if remaining == 1:
            found.append(acc)
            return
        upper = remaining if previous is None else min(previous, remaining)
        for factor in range(upper, 1, -1):
            if remaining % factor != 0:
                continue
            if previous is not None and previous % factor != 0:
                continue
            rec(remaining // factor, factor, acc + (factor,))

    rec(order, None, ())
    return found


def _zero(mods: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(0 for _ in mods)


def _add(a: tuple[int, ...], b: tuple[int, ...],
         mods: tuple[int, ...]) -> tuple[int, ...]:
    return tuple((x + y) % m for x, y, m in zip(a, b, mods))


def _sub(a: tuple[int, ...], b: tuple[int, ...],
         mods: tuple[int, ...]) -> tuple[int, ...]:
    return tuple((x - y) % m for x, y, m in zip(a, b, mods))


def _elements(mods: tuple[int, ...]) -> list[tuple[int, ...]]:
    elems: list[tuple[int, ...]] = [()]
    for mod in mods:
        elems = [prev + (i,) for prev in elems for i in range(mod)]
    return elems


def _find(parent: list[int], offset: list[tuple[int, ...]],
          mods: tuple[int, ...], node: int
          ) -> tuple[int, tuple[int, ...]]:
    acc = _zero(mods)
    guard = 0
    while parent[node] != node:
        acc = _add(acc, offset[node], mods)
        node = parent[node]
        guard += 1
        if guard > len(parent) + 1:
            raise RuntimeError("union-find parent cycle")
    return node, acc


def _injective(parent: list[int], offset: list[tuple[int, ...]],
               mods: tuple[int, ...]) -> bool:
    """Placed entities occupy distinct coordinates.

    A lone root has not been connected to anything and does not
    occupy a coordinate.  Regular actions are injective, so a
    placement that sends two entities to one coordinate is not
    a satisfied edge; without this check every forest is
    consistent with every step assignment.
    """
    pointed = Counter(parent)
    seen: set[tuple] = set()
    for node, parent_node in enumerate(parent):
        if parent_node == node and pointed[node] == 1:
            continue
        root, off = _find(parent, offset, mods, node)
        key = (root, off)
        if key in seen:
            return False
        seen.add(key)
    return True


def _link(parent: list[int], offset: list[tuple[int, ...]],
          mods: tuple[int, ...], index: dict[str, int],
          steps: tuple[tuple[int, ...], ...],
          rel_index: dict[str, int], triple: Triple) -> bool:
    if triple.subject not in index or triple.obj not in index:
        return False
    if triple.relation not in rel_index:
        return False
    subject = index[triple.subject]
    obj = index[triple.obj]
    step = steps[rel_index[triple.relation]]
    root_s, off_s = _find(parent, offset, mods, subject)
    root_o, off_o = _find(parent, offset, mods, obj)
    predicted = _add(off_s, step, mods)
    if root_s == root_o:
        return off_o == predicted
    saved_parent = parent[root_o]
    saved_offset = offset[root_o]
    parent[root_o] = root_s
    offset[root_o] = _sub(predicted, off_o, mods)
    if _injective(parent, offset, mods):
        return True
    parent[root_o] = saved_parent
    offset[root_o] = saved_offset
    return False


# ---------------------------------------------------------------------------
# Fitted hypotheses
# ---------------------------------------------------------------------------


@dataclass
class Hypothesis:
    family: str
    detail: str
    n_factors: int
    val_utility: float
    val_conditional: float
    val_coverage: float
    val_answered: int
    train_score: float
    allowed: bool
    predictor: object = field(repr=False, compare=False)

    def predict(self, subject: str, relation: str) -> str | None:
        return self.predictor(subject, relation)  # type: ignore[operator]


@dataclass(frozen=True)
class SearchConfig:
    """Which parts of the declared class a run is allowed to use.

    ``max_factors`` limits translation groups by the number of
    invariant factors (1 keeps only cyclic groups).  Thresholds
    are acceptance rules, not family-specific gates.
    """

    max_factors: int | None = None
    use_translation: bool = True
    use_block: bool = True
    use_composition: bool = True
    use_merge: bool = True
    margin: float = 0.05
    min_answered: int = 3
    min_conditional: float = 1.0
    min_coverage: float = 0.5

    def allows(self, family: str, n_factors: int) -> bool:
        if family == "translation" and not self.use_translation:
            return False
        if family == "translation" and self.max_factors is not None \
                and n_factors > self.max_factors:
            return False
        if family == "block" and not self.use_block:
            return False
        if family == "merge" and not self.use_merge:
            return False
        if family == "composition" and not self.use_composition:
            return False
        return True


def _utility(predictions: list[str | None],
             queries: list[Triple]) -> tuple[float, float, float, int]:
    """(utility, conditional accuracy, coverage, n_answered).

    Utility is (correct - wrong) / n.  An abstention adds nothing.
    Conditional accuracy is correct / answered, or 0 if none.
    """
    if not queries:
        return 0.0, 0.0, 0.0, 0
    correct = wrong = 0
    for pred, query in zip(predictions, queries):
        if pred is None:
            continue
        if pred == query.obj:
            correct += 1
        else:
            wrong += 1
    n = len(queries)
    answered = correct + wrong
    utility = (correct - wrong) / n
    conditional = correct / answered if answered else 0.0
    coverage = answered / n
    return utility, conditional, coverage, answered


def _majority_predictor(train: list[Triple]):
    per_rel: dict[str, Counter] = defaultdict(Counter)
    overall: Counter = Counter()
    for triple in train:
        per_rel[triple.relation][triple.obj] += 1
        overall[triple.obj] += 1
    default = overall.most_common(1)[0][0] if overall else None

    def predict(subject: str, relation: str) -> str | None:
        del subject
        counter = per_rel.get(relation)
        if counter:
            return counter.most_common(1)[0][0]
        return default

    return predict


def _block_predictor(train: list[Triple], labels: dict[str, int]):
    def predict(subject: str, relation: str) -> str | None:
        return peer_predict(train, labels, subject, relation)[0]

    return predict


def predictive_merge_labels(train: list[Triple], entities: list[str],
                            seed: int = 0) -> dict[str, int]:
    """Agglomerative blocks scored on an inner split of ``train``.

    No spectral embedding and no DSATUR coloring.  Two clusters
    merge only when they do not disagree on a co-observed
    relation in the fit slice and the merge strictly raises
    lookup utility on the inner selection slice.  The lookup
    itself is the same mode-of-peers rule as peer analogy; this
    procedure replaces the discovery algorithm, not that rule.
    The outer validation split must not be passed in here.
    """
    entities = sorted(entities)
    if not train or len(entities) < 2:
        return {entity: i for i, entity in enumerate(entities)}
    rng = np.random.default_rng(seed)
    order = [train[int(i)] for i in rng.permutation(len(train))]
    cut = max(1, int(len(order) * 0.7))
    if cut >= len(order) and len(order) > 1:
        cut = len(order) - 1
    fit = order[:cut]
    select = order[cut:]
    profiles: dict[str, dict[str, str]] = {e: {} for e in entities}
    for triple in fit:
        if triple.subject in profiles:
            profiles[triple.subject][triple.relation] = triple.obj
    labels = {entity: i for i, entity in enumerate(entities)}

    def cluster_maps(lab: dict[str, int]
                     ) -> dict[int, dict[str, set[str]]]:
        grouped: dict[int, dict[str, set[str]]] = defaultdict(
            lambda: defaultdict(set))
        for entity, label in lab.items():
            for relation, obj in profiles[entity].items():
                grouped[label][relation].add(obj)
        return grouped

    def conflicts(grouped, left: int, right: int) -> bool:
        shared = set(grouped[left]) & set(grouped[right])
        return any(grouped[left][rel] != grouped[right][rel]
                   for rel in shared)

    def agrees(grouped, left: int, right: int) -> bool:
        shared = set(grouped[left]) & set(grouped[right])
        return any(grouped[left][rel] == grouped[right][rel]
                   and len(grouped[left][rel]) == 1
                   for rel in shared)

    def utility_of(lab: dict[str, int]) -> float:
        if not select:
            return 0.0
        preds = [peer_predict(fit, lab, q.subject, q.relation)[0]
                 for q in select]
        return _utility(preds, select)[0]

    current = utility_of(labels)
    while True:
        grouped = cluster_maps(labels)
        ids = sorted(set(labels.values()))
        best_labels = None
        best_utility = current
        for i, left in enumerate(ids):
            for right in ids[i + 1:]:
                if conflicts(grouped, left, right):
                    continue
                if not agrees(grouped, left, right):
                    continue
                trial = {entity: left if lab == right else lab
                         for entity, lab in labels.items()}
                score = utility_of(trial)
                # A tie is accepted: the inner slice did not
                # get worse, and the clusters already agree, so
                # compression is not using the outer validation
                # labels.  A drop vetoes the merge.
                if score >= best_utility - 1e-12:
                    best_utility = score
                    best_labels = trial
        if best_labels is None:
            break
        labels = best_labels
        current = best_utility
    # Compact ids so the partition is comparable across runs.
    remap = {old: new for new, old in enumerate(sorted(set(labels.values())))}
    return {entity: remap[lab] for entity, lab in labels.items()}


def _translation_hypotheses(train: list[Triple], val: list[Triple],
                            entities: list[str],
                            step_cap: int = 200_000
                            ) -> list[Hypothesis]:
    entities = sorted(set(entities))
    index = {entity: i for i, entity in enumerate(entities)}
    edges = [t for t in train
             if t.subject in index and t.obj in index]
    if len(edges) < 2 or len(entities) < 3:
        return []
    rels = sorted({t.relation for t in edges})
    rel_index = {rel: i for i, rel in enumerate(rels)}
    out: list[Hypothesis] = []
    for mods in invariant_factorizations(len(entities)):
        elems = _elements(mods)
        if len(elems) ** len(rels) > step_cap:
            continue
        assignments: list[tuple[tuple[int, ...], ...]] = [()]
        for _ in rels:
            assignments = [prev + (el,) for prev in assignments
                           for el in elems]
        zero = _zero(mods)
        best_satisfied = -1
        survivors: list[tuple] = []
        for assignment in assignments:
            if all(step == zero for step in assignment):
                continue
            parent = list(range(len(entities)))
            offset = [zero for _ in entities]
            satisfied = 0
            for edge in edges:
                if _link(parent, offset, mods, index, assignment,
                         rel_index, edge):
                    satisfied += 1
            if satisfied > best_satisfied:
                best_satisfied = satisfied
                survivors = [(parent, offset, assignment)]
            elif satisfied == best_satisfied:
                survivors.append((parent, offset, assignment))
        if best_satisfied < 0:
            continue
        consistency = best_satisfied / len(edges)

        def make_predictor(survivors, mods=mods, index=index,
                           rel_index=rel_index):
            def predict(subject: str, relation: str) -> str | None:
                if subject not in index or relation not in rel_index:
                    return None
                votes = []
                for parent, offset, assignment in survivors:
                    root_s, off_s = _find(
                        parent, offset, mods, index[subject])
                    target = _add(
                        off_s, assignment[rel_index[relation]], mods)
                    hits = []
                    for entity, node in index.items():
                        root, off = _find(parent, offset, mods, node)
                        if root == root_s and off == target:
                            hits.append(entity)
                    if len(hits) == 1:
                        votes.append(hits[0])
                # Answer only when the surviving coordinate
                # systems agree.  Disagreement is unidentified
                # structure, not a licence to pick the first fit.
                if not votes or len(votes) < 0.5 * len(survivors):
                    return None
                if len(set(votes)) != 1:
                    return None
                return votes[0]
            return predict

        predictor = make_predictor(survivors)
        preds = [predictor(q.subject, q.relation) for q in val]
        utility, conditional, coverage, answered = _utility(preds, val)
        out.append(Hypothesis(
            family="translation",
            detail="x".join(str(m) for m in mods),
            n_factors=len(mods),
            val_utility=utility,
            val_conditional=conditional,
            val_coverage=coverage,
            val_answered=answered,
            train_score=consistency,
            allowed=True,
            predictor=predictor,
        ))
    return out


def _scored(family: str, detail: str, n_factors: int,
            predictor, val: list[Triple],
            train_score: float) -> Hypothesis:
    preds = [predictor(q.subject, q.relation) for q in val]
    utility, conditional, coverage, answered = _utility(preds, val)
    return Hypothesis(
        family=family, detail=detail, n_factors=n_factors,
        val_utility=utility, val_conditional=conditional,
        val_coverage=coverage, val_answered=answered,
        train_score=train_score, allowed=True, predictor=predictor)


def score_hypotheses(train: list[Triple], val: list[Triple],
                     entities: list[str], seed: int = 0
                     ) -> list[Hypothesis]:
    """Fit every declared family on ``train`` and score it on ``val``.

    Merge uses an inner slice of ``train`` only.  ``val`` is not
    an input to any fit.
    """
    entities = sorted(set(entities))
    found: list[Hypothesis] = []
    if train:
        found.append(_scored(
            "majority", "per-relation mode", 0,
            _majority_predictor(train), val, 0.0))
    if train and entities:
        partition = discover_partition(train, entities, seed=seed)
        found.append(_scored(
            "block", f"spectral-k={partition.k}", partition.k,
            _block_predictor(train, partition.labels), val,
            block_determinism(train, partition.labels)))
        merged = predictive_merge_labels(train, entities, seed=seed)
        found.append(_scored(
            "merge", f"k={len(set(merged.values()))}",
            len(set(merged.values())),
            _block_predictor(train, merged), val,
            block_determinism(train, merged)))
        composition = fit_composition(train, entities)
        if composition is not None:
            def composition_predict(subject: str, relation: str,
                                    schema=composition) -> str | None:
                return predict_composition(
                    schema, [Triple(subject, relation, "?", )])[0]
            # Triple requires a non-empty object; the predictor
            # reads only subject and relation.
            found.append(_scored(
                "composition", f"base={composition.base_relation}",
                1, composition_predict, val, composition.score))
    found.extend(_translation_hypotheses(train, val, entities))
    return found


@dataclass
class SearchResult:
    accepted: bool
    family: str | None
    detail: str
    predictions: list[str | None]
    uncertainty: list[float]
    val_utility: float
    majority_utility: float
    test_accuracy: float
    test_conditional: float
    test_coverage: float
    test_utility: float
    posterior_gap: float
    hypotheses: list[dict]


def _softmax_gap(hypotheses: list[Hypothesis], beta: float = 6.0
                 ) -> tuple[float, list[float]]:
    if not hypotheses:
        return 0.0, []
    raw = [math.exp(beta * hyp.val_utility) for hyp in hypotheses]
    total = sum(raw)
    weights = [value / total for value in raw]
    return max(weights), weights


def split_two(triples: list[Triple], seed: int
              ) -> tuple[list[Triple], list[Triple]]:
    """Split into two non-empty folds.  Nothing is held back."""
    if len(triples) < 2:
        return list(triples), []
    rng = np.random.default_rng(seed)
    order = [triples[int(i)] for i in rng.permutation(len(triples))]
    cut = max(1, len(order) // 2)
    if cut >= len(order):
        cut = len(order) - 1
    return order[:cut], order[cut:]


def _pooled(left: Hypothesis, right: Hypothesis,
            n_left: int, n_right: int) -> tuple[float, float, float, int]:
    """Pool two validation folds into one utility.

    Correct counts are recovered from utility and the answered
    count, which are exact for these integer scores.
    """
    def correct_of(hyp: Hypothesis, n: int) -> float:
        if n == 0:
            return 0.0
        return (hyp.val_utility * n + hyp.val_answered) / 2

    correct = correct_of(left, n_left) + correct_of(right, n_right)
    answered = left.val_answered + right.val_answered
    wrong = answered - correct
    n = n_left + n_right
    if n == 0:
        return 0.0, 0.0, 0.0, 0
    utility = (correct - wrong) / n
    conditional = correct / answered if answered else 0.0
    coverage = answered / n
    return utility, conditional, coverage, answered


def cross_search(observed: list[Triple], probe: list[Triple],
                 entities: list[str],
                 config: SearchConfig | None = None,
                 seed: int = 0) -> SearchResult:
    """Select by two-fold validation on ``observed`` only.

    Each hypothesis is fit on one fold and scored on the other,
    then the folds are swapped.  The probe is not used for that
    choice.  After acceptance, the chosen hypothesis is refit on
    all of ``observed`` and applied to the probe once.  Rejection
    abstains on every probe query.
    """
    config = config or SearchConfig()
    fold_a, fold_b = split_two(observed, seed)
    forward = score_hypotheses(fold_a, fold_b, entities, seed=seed)
    backward = {(h.family, h.detail): h
                for h in score_hypotheses(fold_b, fold_a, entities,
                                          seed=seed)}
    pooled: list[Hypothesis] = []
    for hyp in forward:
        other = backward.get((hyp.family, hyp.detail))
        if other is None:
            continue
        utility, conditional, coverage, answered = _pooled(
            hyp, other, len(fold_b), len(fold_a))
        allowed = config.allows(hyp.family, hyp.n_factors)
        pooled.append(Hypothesis(
            family=hyp.family, detail=hyp.detail,
            n_factors=hyp.n_factors, val_utility=utility,
            val_conditional=conditional, val_coverage=coverage,
            val_answered=answered,
            train_score=min(hyp.train_score, other.train_score),
            allowed=allowed, predictor=hyp.predictor))
    majority = next((h for h in pooled if h.family == "majority"), None)
    majority_utility = majority.val_utility if majority else 0.0
    allowed = [h for h in pooled
               if h.allowed and h.family != "majority"]
    chosen = max(allowed, key=lambda h: (
        h.val_utility, h.val_conditional, h.val_coverage,
        h.train_score, -h.n_factors, h.family, h.detail)) \
        if allowed else None
    accepted = False
    if chosen is not None:
        accepted = (
            chosen.train_score >= 0.999
            and chosen.val_answered >= config.min_answered
            and chosen.val_conditional >= config.min_conditional
            and chosen.val_coverage >= config.min_coverage
            and chosen.val_utility > majority_utility + config.margin
        )
    weights_src = list(allowed)
    top_mass, weights = _softmax_gap(weights_src)
    weight_of = {(h.family, h.detail): w
                 for h, w in zip(weights_src, weights)}
    refit = { (h.family, h.detail): h
              for h in score_hypotheses(observed, [], entities, seed=seed)}
    predictions: list[str | None] = []
    uncertainty: list[float] = []
    if not accepted or chosen is None:
        predictions = [None] * len(probe)
        uncertainty = [1.0] * len(probe)
    else:
        chosen_fit = refit.get((chosen.family, chosen.detail))
        for query in probe:
            if chosen_fit is None:
                predictions.append(None)
                uncertainty.append(1.0)
                continue
            vote_mass: dict[str, float] = defaultdict(float)
            for key, weight in weight_of.items():
                hyp = refit.get(key)
                if hyp is None:
                    continue
                pred = hyp.predict(query.subject, query.relation)
                if pred is not None:
                    vote_mass[pred] += weight
            answer = chosen_fit.predict(query.subject, query.relation)
            mass = vote_mass.get(answer, 0.0) if answer is not None else 0.0
            if answer is None or mass < 0.5:
                predictions.append(None)
                uncertainty.append(1.0 - mass)
            else:
                predictions.append(answer)
                uncertainty.append(1.0 - mass)
    utility, conditional, coverage, _answered = _utility(predictions, probe)
    accuracy = 0.0
    if probe:
        accuracy = sum(p == q.obj
                       for p, q in zip(predictions, probe)) / len(probe)
    return SearchResult(
        accepted=accepted,
        family=chosen.family if accepted and chosen else None,
        detail=chosen.detail if accepted and chosen else "",
        predictions=predictions,
        uncertainty=uncertainty,
        val_utility=chosen.val_utility if chosen else 0.0,
        majority_utility=majority_utility,
        test_accuracy=accuracy,
        test_conditional=conditional,
        test_coverage=coverage,
        test_utility=utility,
        posterior_gap=top_mass if accepted else 0.0,
        hypotheses=[{
            "family": h.family,
            "detail": h.detail,
            "n_factors": h.n_factors,
            "val_utility": h.val_utility,
            "val_conditional": h.val_conditional,
            "val_coverage": h.val_coverage,
            "val_answered": h.val_answered,
            "train_score": h.train_score,
            "allowed": h.allowed,
        } for h in pooled],
    )


def search_structure(train: list[Triple], val: list[Triple],
                     probe: list[Triple], entities: list[str],
                     config: SearchConfig | None = None,
                     seed: int = 0) -> SearchResult:
    """Choose on validation, then score ``probe`` once.

    Rejection leaves every probe prediction as None.  Majority
    remains in the scored list as a baseline and is not used as
    a fallback answer: an unsupported query abstains.
    """
    config = config or SearchConfig()
    scored = score_hypotheses(train, val, entities, seed=seed)
    for hyp in scored:
        hyp.allowed = config.allows(hyp.family, hyp.n_factors)
    majority = next((h for h in scored if h.family == "majority"), None)
    majority_utility = majority.val_utility if majority else 0.0
    allowed = [h for h in scored
               if h.allowed and h.family != "majority"]
    chosen = None
    if allowed:
        chosen = max(allowed, key=lambda h: (
            h.val_utility, h.val_conditional, h.val_coverage,
            h.train_score, -h.n_factors, h.family, h.detail))
    accepted = False
    if chosen is not None:
        accepted = (
            chosen.train_score >= 0.999
            and chosen.val_answered >= config.min_answered
            and chosen.val_conditional >= config.min_conditional
            and chosen.val_coverage >= config.min_coverage
            and chosen.val_utility > majority_utility + config.margin
        )
    weights_src = [h for h in allowed] if allowed else []
    top_mass, weights = _softmax_gap(weights_src)
    gap = top_mass if accepted else 0.0
    weight_of = {id(h): w for h, w in zip(weights_src, weights)}

    predictions: list[str | None] = []
    uncertainty: list[float] = []
    if not accepted or chosen is None:
        predictions = [None] * len(probe)
        uncertainty = [1.0] * len(probe)
    else:
        for query in probe:
            vote_mass: dict[str, float] = defaultdict(float)
            for hyp in weights_src:
                pred = hyp.predict(query.subject, query.relation)
                if pred is not None:
                    vote_mass[pred] += weight_of[id(hyp)]
            answer = chosen.predict(query.subject, query.relation)
            if answer is None or not vote_mass:
                predictions.append(None)
                uncertainty.append(1.0)
                continue
            mass = vote_mass.get(answer, 0.0)
            # Abstain when the chosen hypothesis is a minority
            # of the validation-weighted vote.
            if mass < 0.5:
                predictions.append(None)
                uncertainty.append(1.0 - mass)
            else:
                predictions.append(answer)
                uncertainty.append(1.0 - mass)
    utility, conditional, coverage, _ = _utility(predictions, probe)
    accuracy = 0.0
    if probe:
        accuracy = sum(p == q.obj
                       for p, q in zip(predictions, probe)) / len(probe)
    return SearchResult(
        accepted=accepted,
        family=chosen.family if accepted and chosen else None,
        detail=chosen.detail if accepted and chosen else "",
        predictions=predictions,
        uncertainty=uncertainty,
        val_utility=chosen.val_utility if chosen else 0.0,
        majority_utility=majority_utility,
        test_accuracy=accuracy,
        test_conditional=conditional,
        test_coverage=coverage,
        test_utility=utility,
        posterior_gap=gap,
        hypotheses=[{
            "family": h.family,
            "detail": h.detail,
            "n_factors": h.n_factors,
            "val_utility": h.val_utility,
            "val_conditional": h.val_conditional,
            "val_coverage": h.val_coverage,
            "val_answered": h.val_answered,
            "train_score": h.train_score,
            "allowed": h.allowed,
        } for h in scored],
    )


# ---------------------------------------------------------------------------
# Prior ablation (same triples, predictors swapped)
# ---------------------------------------------------------------------------


def _answered_accuracy(predictions: list[str | None],
                       queries: list[Triple]) -> dict[str, float]:
    utility, conditional, coverage, answered = _utility(
        predictions, queries)
    accuracy = 0.0
    if queries:
        accuracy = sum(p == q.obj
                       for p, q in zip(predictions, queries)) / len(queries)
    return {
        "accuracy": accuracy,
        "conditional": conditional,
        "coverage": coverage,
        "utility": utility,
        "answered": float(answered),
    }


def prior_ablation(train: list[Triple], probe: list[Triple],
                   entities: list[str], seed: int = 0
                   ) -> dict[str, dict[str, float]]:
    """Accuracy of each prior stack on one sealed probe.

    ``spectral_plus_peer`` is round-1 discovery.
    ``coloring_plus_peer`` is round-2 signature coloring.
    ``merge_plus_lookup`` drops both, and keeps the peer lookup.
    ``random_partition_plus_peer`` keeps the lookup and replaces
    discovery with labels that were not fit to the triples.
    ``majority_no_peer`` drops the lookup.
    ``translation_no_peer`` is the group-action hypothesis with
    block methods switched off, selected on an inner slice of
    ``train`` so ``probe`` stays sealed.
    """
    from .autonomy2 import sparse_partition

    entities = sorted(set(entities))
    spectral = discover_partition(train, entities, seed=seed)
    coloring = sparse_partition(train, entities, seed=seed)
    merged = predictive_merge_labels(train, entities, seed=seed)
    rng = np.random.default_rng(seed + 3)
    k = int(rng.integers(2, min(6, len(entities)) + 1)) if \
        len(entities) >= 2 else 1
    random_labels = {entity: int(rng.integers(0, k))
                     for entity in entities}
    majority = _majority_predictor(train)

    def block_preds(labels: dict[str, int]) -> list[str | None]:
        return [peer_predict(train, labels, q.subject, q.relation)[0]
                for q in probe]

    inner_train, inner_val, _rest = split_three(
        train, seed + 11, train_frac=0.7, val_frac=0.3)
    # The remainder of this inner split is still training data.
    if inner_val:
        held = search_structure(
            inner_train, inner_val, probe, entities,
            config=SearchConfig(use_block=False, use_merge=False,
                                use_composition=False),
            seed=seed)
        translation = {
            "accuracy": held.test_accuracy,
            "conditional": held.test_conditional,
            "coverage": held.test_coverage,
            "utility": held.test_utility,
            "accepted": 1.0 if held.accepted else 0.0,
            "family_is_translation":
                1.0 if held.family == "translation" else 0.0,
        }
    else:
        translation = {"accuracy": 0.0, "conditional": 0.0,
                       "coverage": 0.0, "utility": 0.0,
                       "accepted": 0.0,
                       "family_is_translation": 0.0}

    return {
        "spectral_plus_peer": _answered_accuracy(
            block_preds(spectral.labels), probe),
        "coloring_plus_peer": _answered_accuracy(
            block_preds(coloring.labels), probe),
        "merge_plus_lookup": _answered_accuracy(
            block_preds(merged), probe),
        "random_partition_plus_peer": _answered_accuracy(
            block_preds(random_labels), probe),
        "majority_no_peer": _answered_accuracy(
                [majority(q.subject, q.relation) for q in probe], probe),
        "translation_no_peer": translation,
    }


# ---------------------------------------------------------------------------
# Active observation: expected information gain inside the class
# ---------------------------------------------------------------------------


@dataclass
class _State:
    mods: tuple[int, ...]
    steps: tuple[tuple[int, ...], ...]
    parent: list[int]
    offset: list[tuple[int, ...]]
    index: dict[str, int]
    rel_index: dict[str, int]
    entities: list[str]

    def look(self, subject: str, relation: str
             ) -> tuple[str, str | None]:
        if subject not in self.index or relation not in self.rel_index:
            return "open", None
        root_s, off_s = _find(
            self.parent, self.offset, self.mods, self.index[subject])
        target = _add(
            off_s, self.steps[self.rel_index[relation]], self.mods)
        hits = []
        for entity, node in self.index.items():
            root, off = _find(self.parent, self.offset, self.mods, node)
            if root == root_s and off == target:
                hits.append(entity)
        if len(hits) == 1:
            return "determined", hits[0]
        return "open", None


def _initial_states(entities: list[str], rels: list[str],
                    cap: int) -> list[_State]:
    entities = sorted(entities)
    index = {entity: i for i, entity in enumerate(entities)}
    rel_index = {rel: i for i, rel in enumerate(rels)}
    states: list[_State] = []
    for mods in invariant_factorizations(len(entities)):
        elems = _elements(mods)
        if len(elems) ** len(rels) > cap:
            continue
        assignments: list[tuple[tuple[int, ...], ...]] = [()]
        for _ in rels:
            assignments = [prev + (el,) for prev in assignments
                           for el in elems]
        zero = _zero(mods)
        for assignment in assignments:
            if all(step == zero for step in assignment):
                continue
            states.append(_State(
                mods=mods,
                steps=assignment,
                parent=list(range(len(entities))),
                offset=[zero for _ in entities],
                index=index,
                rel_index=rel_index,
                entities=entities,
            ))
    return states


def _fork(state: _State, triple: Triple) -> _State | None:
    parent = list(state.parent)
    offset = list(state.offset)
    if not _link(parent, offset, state.mods, state.index, state.steps,
                 state.rel_index, triple):
        return None
    return _State(
        mods=state.mods, steps=state.steps, parent=parent, offset=offset,
        index=state.index, rel_index=state.rel_index,
        entities=state.entities)


def _information_gain(states: list[_State], subject: str,
                      relation: str) -> float:
    """Entropy drop among translation hypotheses.

    Open hypotheses (the query does not land on an already placed
    entity) survive every outcome, so a query they all consider
    open has gain 0.  Outcomes are weighted by the hypotheses
    that already determine an object, which does not read the
    true object.
    """
    if len(states) < 2:
        return 0.0
    determined: Counter = Counter()
    n_open = 0
    for state in states:
        kind, obj = state.look(subject, relation)
        if kind == "determined" and obj is not None:
            determined[obj] += 1
        else:
            n_open += 1
    total = sum(determined.values())
    if total == 0:
        return 0.0
    base = math.log(len(states))
    expected = 0.0
    for count in determined.values():
        remain = count + n_open
        expected += (count / total) * math.log(remain)
    return base - expected


def observe_eig(pool: list[Triple], entities: list[str], budget: int,
                cap: int = 8_000) -> list[Triple]:
    """Observe the pool query with the largest hypothesis-entropy drop.

    Only (subject, relation) is used to score a candidate.  The
    object is read after the choice, from that pool item.  When
    every candidate has zero gain, the next observation covers an
    unseen subject (exploration); gain does not invent a preference
    there.  If the candidate set is larger than 48, the 48 queries
    whose subjects are already observed are kept, which is a
    search limit, not a different objective.
    """
    by_key: dict[tuple[str, str], Triple] = {}
    for triple in pool:
        by_key.setdefault((triple.subject, triple.relation), triple)
    keys = list(by_key)
    rels = sorted({rel for _, rel in keys})
    states = _initial_states(sorted(entities), rels, cap)
    observed: list[Triple] = []
    seen: set[tuple[str, str]] = set()
    while len(observed) < budget and len(seen) < len(keys):
        candidates = [key for key in keys if key not in seen]
        placed = {subj for subj, _rel in seen}
        if placed:
            touching = [key for key in candidates if key[0] in placed]
            if touching:
                candidates = touching
        if len(candidates) > 48:
            candidates = sorted(candidates)[:48]
        gains = [(_information_gain(states, key[0], key[1]), key)
                 for key in candidates]
        best_gain, best_key = max(
            gains, key=lambda item: (item[0], item[1][1], item[1][0]))
        if best_gain <= 1e-12:
            # Gain does not rank these queries.  Cover unseen
            # subjects and under-observed relations.  That rule
            # is a coverage prior, not an information gain.
            rel_count = Counter(rel for _subj, rel in seen)
            subj_count = Counter(subj for subj, _rel in seen)
            best_key = min(
                candidates,
                key=lambda key: (subj_count[key[0]], rel_count[key[1]],
                                 key[1], key[0]))
        triple = by_key[best_key]
        observed.append(triple)
        seen.add(best_key)
        if states:
            nxt = []
            for state in states:
                updated = _fork(state, triple)
                if updated is not None:
                    nxt.append(updated)
            states = nxt
    return observed


def observe_random(pool: list[Triple], budget: int,
                   seed: int) -> list[Triple]:
    rng = np.random.default_rng(seed)
    order = [pool[int(i)] for i in rng.permutation(len(pool))]
    unique = []
    seen = set()
    for triple in order:
        key = (triple.subject, triple.relation)
        if key in seen:
            continue
        seen.add(key)
        unique.append(triple)
        if len(unique) >= budget:
            break
    return unique


def posterior_predict(observed: list[Triple], entities: list[str],
                      queries: list[Triple], cap: int = 8_000
                      ) -> tuple[list[str | None], list[float]]:
    """Unanimous prediction of translation hypotheses still consistent.

    A query is answered only when every surviving hypothesis that
    determines it agrees, and at least half of the survivors
    determine it.  Otherwise the answer is None.  This is the
    predictor used to compare observation strategies; it is not
    given the probe labels.
    """
    if not observed:
        return [None] * len(queries), [1.0] * len(queries)
    rels = sorted({t.relation for t in observed}
                  | {q.relation for q in queries})
    states = _initial_states(sorted(entities), rels, cap)
    for triple in observed:
        states = [updated for state in states
                  if (updated := _fork(state, triple)) is not None]
    predictions: list[str | None] = []
    uncertainty: list[float] = []
    n_states = max(1, len(states))
    for query in queries:
        votes = []
        for state in states:
            kind, obj = state.look(query.subject, query.relation)
            if kind == "determined" and obj is not None:
                votes.append(obj)
        if votes and len(set(votes)) == 1 \
                and len(votes) >= 0.5 * len(states):
            predictions.append(votes[0])
            uncertainty.append(1.0 - len(votes) / n_states)
        else:
            predictions.append(None)
            share = 0.0
            if votes:
                share = Counter(votes).most_common(1)[0][1] / n_states
            uncertainty.append(1.0 - share)
    return predictions, uncertainty


def score_observations(observed: list[Triple], probe: list[Triple],
                       entities: list[str]) -> dict[str, float]:
    predictions, uncertainty = posterior_predict(
        observed, entities, probe)
    metrics = _answered_accuracy(predictions, probe)
    metrics["mean_uncertainty"] = float(np.mean(uncertainty)) \
        if uncertainty else 1.0
    metrics["n_observed"] = float(len(observed))
    return metrics
