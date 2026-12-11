"""Autonomy round 2: sparse discovery, schema choice, noisy gates.

Round 1 (``autonomy.py``) left three measured limits, attacked
here without claiming anything like AGI:

1. **Sparse-observation partition discovery.**  At 48 triples
   (~1 per entity) spectral discovery collapsed (purity 0.400).
   Two changes: (a) inference by *signature constraint
   coloring* -- entities with identical observed profiles form
   signature classes, classes that disagree on a co-observed
   relation cannot share a block, and the partition is a
   minimum coloring of that incompatibility graph (DSATUR);
   (b) *active observation* that first covers entities with a
   comparable (frequently observed) relation, then observes
   "bridge" triples -- a new relation for an already-covered
   entity whose (block, relation) cell is still unknown -- so
   signature classes become linkable and block modes for other
   relations get learned.  Purity alone rewards over-splitting,
   so pairwise F1 against the truth is reported alongside.
2. **Non-block schemas + schema selection.**  The ring family
   is not block structure; it is *cyclic translation*
   structure: positions on Z_n, each relation a fixed step.
   Steps are solved algebraically (candidate step tuples scored
   by how many observed edge equations they satisfy), because
   spectral circular embedding double-wraps when antipodal
   edges identify opposite points (measured failure, kept in
   the README).  A third schema, *relation composition*
   (one base relation whose powers explain other relations),
   covers hierarchy/tree structure.  The system scores all
   three schemas on the target's own observed triples and
   chooses; forced-wrong-schema accuracy is measured too.
3. **Noisy-target schema application.**  Round 1's determinism
   gate (0.8) mostly abstained at 25% noise.  Here the gate
   threshold is swept (accuracy/coverage tradeoff), iterative
   mode-consistency cleaning is measured, and per-query
   abstention by entity assignment margin (best vs runner-up
   block score) trades coverage for conditional accuracy.
   Vote share was tried first and does not work after
   cleaning (votes become unanimous); that failure is recorded.

Honest scope: three deterministic synthetic families supplied
by the experimenter (group-shift, ring, tree).  The schema
*forms* (block, cyclic translation, composition), the
similarity/coloring machinery, and the active-observation
scoring are human-designed priors; which schema fits, the
partition, positions, steps, base relation, query choices,
and gate operating point are measured/chosen by the system.
Fixture success and real-environment validity remain
separate; no AGI claim is made.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .autonomy import (Partition, _majority_accuracy, _noisy,
                       _peer_accuracy, _renamed_group_world, _truth,
                       block_determinism, discover_partition,
                       peer_predict)
from .generalization import (World, _split, make_group_shift_world,
                             make_ring_world)
from .graph import Triple


@lru_cache(maxsize=64)
def _discover_cached(triples: tuple, entities: tuple,
                     seed: int) -> Partition:
    return discover_partition(list(triples), list(entities), seed=seed)  # cached wrapper


def _discover(triples, entities, seed=0):
    return _discover_cached(tuple(triples), tuple(sorted(entities)),
                            seed)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def pairwise_f1(labels: dict[str, int], truth: dict[str, str]) -> float:
    """Pairwise precision/recall F1 of a partition vs truth.

    Unlike purity, this penalizes over-splitting (pure
    sub-blocks) as well as merging.
    """
    entities = [e for e in labels if e in truth]
    tp = fp = fn = 0
    for i, a in enumerate(entities):
        for b in entities[i + 1:]:
            same_pred = labels[a] == labels[b]
            same_true = truth[a] == truth[b]
            tp += same_pred and same_true
            fp += same_pred and not same_true
            fn += same_true and not same_pred
    if tp == 0:
        return 0.0
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return 2 * precision * recall / (precision + recall)


# ---------------------------------------------------------------------------
# 1a. Signature constraint coloring (sparse partition inference)
# ---------------------------------------------------------------------------


@dataclass
class SparsePartition:
    labels: dict[str, int]
    k: int
    method: str = "constraint_coloring"

    def purity(self, truth: dict[str, str]) -> float:
        return Partition(self.labels, self.k).purity(truth)


def _profiles(triples: list[Triple],
              entities: list[str]) -> dict[str, dict[str, str]]:
    prof: dict[str, dict[str, str]] = {e: {} for e in entities}
    for t in triples:
        if t.subject in prof:
            prof[t.subject][t.relation] = t.obj
    return prof


def constraint_partition(triples: list[Triple], entities: list[str],
                         max_k: int = 12,
                         node_limit: int = 200_000
                         ) -> SparsePartition | None:
    """Minimum coloring of signature-class incompatibility.

    Entities sharing an identical observed profile are one
    signature class.  Two classes conflict if they disagree on
    a co-observed relation (they cannot be the same block under
    block determinism).  The smallest k that colors the
    conflict graph is chosen -- k is not supplied.  Returns
    None if no coloring up to ``max_k`` is found within the
    node budget (e.g. heavy noise makes signatures mutually
    incompatible); callers fall back to k-modes/spectral.
    Unobserved entities get block 0 (no evidence; counted
    honestly in purity/F1).
    """
    entities = sorted(entities)
    prof = _profiles(triples, entities)
    sigs: dict[tuple, list[str]] = defaultdict(list)
    for e in entities:
        if prof[e]:
            sigs[tuple(sorted(prof[e].items()))].append(e)
    sig_list = list(sigs)
    n = len(sig_list)
    if n == 0:
        return None
    conflict = np.zeros((n, n), dtype=bool)
    for i in range(n):
        di = dict(sig_list[i])
        for j in range(i + 1, n):
            dj = dict(sig_list[j])
            c = any(r in dj and dj[r] != o for r, o in di.items())
            conflict[i, j] = conflict[j, i] = c
    weights = np.array([len(sigs[s]) for s in sig_list])
    neighbors = [np.flatnonzero(conflict[i]) for i in range(n)]

    for k in range(2, max_k + 1):
        color = np.full(n, -1)
        nodes = [0]

        def search(colored: int) -> bool:
            nodes[0] += 1
            if nodes[0] > node_limit:
                return False
            if colored == n:
                return True
            best, best_key = -1, None
            for i in range(n):
                if color[i] >= 0:
                    continue
                sat = len({int(color[j]) for j in neighbors[i]
                           if color[j] >= 0})
                key = (sat, int(weights[i]), len(neighbors[i]))
                if best_key is None or key > best_key:
                    best_key, best = key, i
            i = best
            used = {int(color[j]) for j in neighbors[i]
                    if color[j] >= 0}
            for c in range(k):
                if c in used:
                    continue
                color[i] = c
                if search(colored + 1):
                    return True
                color[i] = -1
                if nodes[0] > node_limit:
                    return False
            return False

        if search(0):
            labels = {e: 0 for e in entities}
            for i, sig in enumerate(sig_list):
                for e in sigs[sig]:
                    labels[e] = int(color[i])
            return SparsePartition(labels, k)
    return None


def kmodes_partition(triples: list[Triple], entities: list[str],
                     k: int | None = None, seed: int = 0,
                     alpha: float = 2.0,
                     restarts: int = 20) -> SparsePartition:
    """Categorical-profile k-modes (noise-tolerant fallback).

    Maximizes matches minus mismatches to block modes; with
    ``k=None`` the block count is chosen by the penalized
    objective ``objective - alpha * k`` over k = 2..12.
    """
    entities = sorted(entities)
    idx = {e: i for i, e in enumerate(entities)}
    rels = sorted({t.relation for t in triples})
    ridx = {r: i for i, r in enumerate(rels)}
    objs = sorted({t.obj for t in triples})
    oidx = {o: i for i, o in enumerate(objs)}
    prof = np.full((len(entities), max(1, len(rels))), -1)
    for t in triples:
        if t.subject in idx and t.relation in ridx:
            prof[idx[t.subject], ridx[t.relation]] = oidx[t.obj]

    def fit(kk: int) -> tuple[int, np.ndarray]:
        rng = np.random.default_rng(seed)
        best: tuple[int, np.ndarray] | None = None
        for _ in range(restarts):
            labels = rng.integers(0, kk, len(entities))
            for _ in range(30):
                modes = np.full((kk, prof.shape[1]), -1)
                for b in range(kk):
                    sub = prof[labels == b]
                    for r in range(prof.shape[1]):
                        vals = sub[:, r]
                        vals = vals[vals >= 0]
                        if len(vals):
                            modes[b, r] = np.bincount(vals).argmax()
                scores = np.zeros((len(entities), kk))
                for b in range(kk):
                    m = modes[b][None, :]
                    known = (prof >= 0) & (m >= 0)
                    scores[:, b] = np.where(
                        known, np.where(prof == m, 1, -1), 0).sum(axis=1)
                new = scores.argmax(axis=1)
                if (new == labels).all():
                    break
                labels = new
            modes = np.full((kk, prof.shape[1]), -1)
            for b in range(kk):
                sub = prof[labels == b]
                for r in range(prof.shape[1]):
                    vals = sub[:, r]
                    vals = vals[vals >= 0]
                    if len(vals):
                        modes[b, r] = np.bincount(vals).argmax()
            obj = 0
            for i in range(len(entities)):
                m = modes[labels[i]]
                known = (prof[i] >= 0) & (m >= 0)
                obj += int(np.where(prof[i][known] == m[known],
                                     1, -1).sum())
            if best is None or obj > best[0]:
                best = (obj, labels.copy())
        assert best is not None
        return best

    if k is not None:
        _, labels = fit(k)
        chosen_k = k
    else:
        candidates = []
        for kk in range(2, 13):
            obj, labels = fit(kk)
            candidates.append((obj - alpha * kk, kk, labels))
        _, chosen_k, labels = max(candidates, key=lambda c: c[0])
    return SparsePartition(
        {e: int(labels[i]) for i, e in enumerate(entities)},
        chosen_k, method="kmodes")


def sparse_partition(triples: list[Triple], entities: list[str],
                     seed: int = 0) -> SparsePartition:
    """Constraint coloring, falling back to k-modes."""
    result = constraint_partition(triples, entities)
    if result is not None:
        return result
    return kmodes_partition(triples, entities, seed=seed)


# ---------------------------------------------------------------------------
# 1b. Active sparse observation: comparability cover, then bridges
# ---------------------------------------------------------------------------


def active_sparse_observation(pool: list[Triple],
                              entities: list[str], budget: int,
                              seed: int = 0,
                              cover_frac: float = 0.625
                              ) -> list[Triple]:
    """Greedily choose which pool triples to observe.

    Phase 1 (comparability cover): observe uncovered entities
    under the relation already observed for the most entities,
    so profiles are mutually comparable.  Phase 2 (bridges):
    score candidates by unknown (block, relation) cells first
    -- a new relation for a covered entity links its signature
    class to other classes and teaches that block's mode --
    while still valuing coverage of unobserved entities.
    ``cover_frac`` is the fraction of entities covered before
    bridging starts; it is a design parameter, ablated in the
    experiment (covering everyone first is worse early,
    bridging too early is worse late).
    Only (subject, relation) of pool items is used for choice,
    never their objects.
    """
    pool = list(pool)
    observed: list[Triple] = []
    target_cover = int(len(entities) * cover_frac)
    while len(observed) < budget and pool:
        covered = {t.subject for t in observed}
        if len(covered) >= target_cover:
            break
        rel_entities: dict[str, set[str]] = defaultdict(set)
        for t in observed:
            rel_entities[t.relation].add(t.subject)
        candidates = [t for t in pool if t.subject not in covered]
        if not candidates:
            break
        chosen = max(candidates,
                     key=lambda t: len(rel_entities[t.relation]))
        observed.append(chosen)
        pool.remove(chosen)

    labels: dict[str, int] | None = None
    since_refit = 10 ** 9
    while len(observed) < budget and pool:
        if labels is None or since_refit >= 6:
            labels = sparse_partition(observed, entities,
                                      seed=seed).labels
            since_refit = 0
        covered = {t.subject for t in observed}
        cell = Counter((labels[t.subject], t.relation)
                       for t in observed if t.subject in labels)
        ent_count = Counter(t.subject for t in observed)
        rel_count = Counter(t.relation for t in observed)
        seen = {(t.subject, t.relation) for t in observed}
        candidates = [t for t in pool
                      if (t.subject, t.relation) not in seen]
        if not candidates:
            break

        def score(t: Triple) -> float:
            c = cell[(labels.get(t.subject, -1), t.relation)]
            s = (3.0 if c == 0 else 0.0) + 1.0 / (1 + c) \
                + 0.05 * rel_count[t.relation] / max(1, len(observed))
            if t.subject not in covered:
                s += 1.5
            else:
                s += 0.5 / (1 + ent_count[t.subject])
            return s

        chosen = max(candidates, key=score)
        observed.append(chosen)
        pool.remove(chosen)
        since_refit += 1
    return observed


# ---------------------------------------------------------------------------
# 2a. Cyclic translation schema (ring structure)
# ---------------------------------------------------------------------------


@dataclass
class CyclicSchema:
    positions: dict[str, int]
    steps: dict[str, int]
    consistency: float          # fraction of observed edges satisfied
    injective: bool
    n_edges: int


def _refine_positions(edges: list[Triple], entities: list[str],
                      steps: dict[str, int],
                      init: dict[str, int]) -> dict[str, int]:
    """Coordinate ascent on positions given steps.

    Maximizes satisfied incident edges with a collision
    penalty, so noisy spanning-tree positions can recover.
    """
    n = len(entities)
    pos = dict(init)
    incident: dict[str, list[tuple[str, int, bool]]] = defaultdict(list)
    for t in edges:
        if t.relation in steps:
            incident[t.subject].append((t.obj, steps[t.relation], True))
            incident[t.obj].append((t.subject, steps[t.relation], False))
    for _ in range(10):
        changed = False
        occupancy = Counter(pos.values())
        for e in entities:
            if not incident[e]:
                continue
            best_p, best_score = pos[e], None
            for p in range(n):
                score = 0
                for other, step, forward in incident[e]:
                    want = (p + step) % n if forward else (p - step) % n
                    score += want == pos[other]
                score -= 2 * (occupancy[p] - (1 if pos[e] == p else 0))
                if best_score is None or score > best_score:
                    best_score, best_p = score, p
            if best_p != pos[e]:
                occupancy[pos[e]] -= 1
                occupancy[best_p] += 1
                pos[e] = best_p
                changed = True
        if not changed:
            break
    return pos


_CYCLIC_CACHE: dict = {}


def fit_cyclic(triples: list[Triple], entities: list[str],
               max_candidates: int = 300_000) -> CyclicSchema | None:
    key = (tuple(triples), tuple(sorted(entities)), max_candidates)
    if key not in _CYCLIC_CACHE:
        _CYCLIC_CACHE[key] = _fit_cyclic_impl(
            triples, entities, max_candidates)
    return _CYCLIC_CACHE[key]


def _fit_cyclic_impl(triples: list[Triple], entities: list[str],
               max_candidates: int = 300_000) -> CyclicSchema | None:
    """Solve positions/steps for cyclic translation structure.

    Model: ``pos[obj] = pos[subject] + step[relation] (mod n)``.
    Candidate step tuples (one relation fixed as generator,
    step 1, which fixes scale/reflection) are scored by how
    many observed edge equations they satisfy; the best few
    get position refinement.  Enumeration is n^(R-1), so this
    abstains (None) when that exceeds ``max_candidates`` or
    when objects are not entities.  Degenerate all-zero steps
    are excluded.
    """
    entities = sorted(entities)
    idx = {e: i for i, e in enumerate(entities)}
    n = len(entities)
    edges = [t for t in triples
             if t.subject in idx and t.obj in idx]
    if not edges or n < 3:
        return None
    rels = sorted({t.relation for t in edges})
    ridx = {r: i for i, r in enumerate(rels)}
    R = len(rels)
    if n ** max(1, R - 1) > max_candidates:
        return None
    # Spanning-forest coefficients: pos[e] = C[e] . steps
    adjacency: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    for t in edges:
        adjacency[t.subject].append((t.obj, ridx[t.relation], 1))
        adjacency[t.obj].append((t.subject, ridx[t.relation], -1))
    coeff = np.zeros((n, R), dtype=int)
    seen = np.zeros(n, dtype=bool)
    for start in entities:
        if seen[idx[start]]:
            continue
        seen[idx[start]] = True
        queue = deque([start])
        while queue:
            u = queue.popleft()
            for v, r, sign in adjacency[u]:
                if not seen[idx[v]]:
                    seen[idx[v]] = True
                    coeff[idx[v]] = coeff[idx[u]]
                    coeff[idx[v], r] += sign
                    queue.append(v)
    # Edge equations: (C[obj] - C[subject] - e_relation) . steps = 0
    eq = np.zeros((len(edges), R), dtype=int)
    for i, t in enumerate(edges):
        eq[i] = coeff[idx[t.obj]] - coeff[idx[t.subject]]
        eq[i, ridx[t.relation]] -= 1

    best: CyclicSchema | None = None
    for g in range(R):
        others = [r for r in range(R) if r != g]
        if others:
            grids = np.indices((n,) * len(others)).reshape(
                len(others), -1).T
        else:
            grids = np.zeros((1, 0), dtype=int)
        cand = np.zeros((len(grids), R), dtype=int)
        cand[:, g] = 1
        if others:
            cand[:, others] = grids
        scores = np.zeros(len(cand), dtype=int)
        for i in range(0, len(cand), 20_000):
            chunk = cand[i:i + 20_000]
            scores[i:i + 20_000] = (
                (chunk @ eq.T) % n == 0).sum(axis=1) \
                - 1000 * (chunk == 0).any(axis=1)
        for ti in np.argsort(-scores)[:30]:
            step_vec = cand[ti]
            steps = {rels[r]: int(step_vec[r] % n) for r in range(R)}
            raw = (coeff @ step_vec) % n
            init = {e: int(raw[idx[e]]) for e in entities}
            pos = _refine_positions(edges, entities, steps, init)
            satisfied = sum(
                (pos[t.subject] + steps[t.relation]) % n == pos[t.obj]
                for t in edges)
            injective = len(set(pos.values())) == n
            schema = CyclicSchema(
                positions=pos, steps=steps,
                consistency=satisfied / len(edges),
                injective=injective, n_edges=len(edges))
            key = (schema.consistency, schema.injective)
            if best is None or key > (best.consistency,
                                      best.injective):
                best = schema
    return best


def predict_cyclic(schema: CyclicSchema | None, entities: list[str],
                   queries: list[Triple]) -> list[str | None]:
    if schema is None:
        return [None] * len(queries)
    inverse = {p: e for e, p in schema.positions.items()}
    n = len(entities)
    out: list[str | None] = []
    for q in queries:
        if q.subject in schema.positions \
                and q.relation in schema.steps:
            out.append(inverse.get(
                (schema.positions[q.subject]
                 + schema.steps[q.relation]) % n))
        else:
            out.append(None)
    return out


# ---------------------------------------------------------------------------
# 2b. Relation composition schema (hierarchy structure)
# ---------------------------------------------------------------------------


@dataclass
class CompositionSchema:
    base_relation: str
    explained: dict[str, tuple[int, float]]  # relation -> (power, agree)
    powers: dict[int, dict[str, str]] = field(default_factory=dict)
    score: float = 0.0        # explained relations / all relations


def fit_composition(triples: list[Triple],
                    entities: list[str]) -> CompositionSchema | None:
    """Find a base relation whose powers explain other relations.

    Relation mappings are subject -> modal object.  For each
    candidate base relation, its powers (base, base∘base, ...)
    are compared with every relation's mapping; a relation is
    explained if some power agrees on >= 80% of co-observed
    subjects.  The base explaining the most relations wins.
    """
    entity_set = set(entities)
    rels = sorted({t.relation for t in triples
                   if t.subject in entity_set and t.obj in entity_set})
    if not rels:
        return None
    mapping: dict[str, dict[str, str]] = {}
    for r in rels:
        votes: dict[str, Counter] = defaultdict(Counter)
        for t in triples:
            if t.relation == r and t.obj in entity_set:
                votes[t.subject][t.obj] += 1
        mapping[r] = {s: c.most_common(1)[0][0]
                      for s, c in votes.items()}

    def compose(g: dict[str, str], h: dict[str, str]
                ) -> dict[str, str]:
        return {s: g[v] for s, v in h.items() if v in g}

    best: CompositionSchema | None = None
    for base in rels:
        powers = {1: mapping[base]}
        current = mapping[base]
        for p in range(2, 5):
            current = compose(mapping[base], current)
            powers[p] = current
        explained: dict[str, tuple[int, float]] = {}
        for r in rels:
            best_power, best_agree = None, 0.0
            for p, mp in powers.items():
                common = [s for s in mapping[r] if s in mp]
                if len(common) < 5:
                    continue
                agree = float(np.mean(
                    [mp[s] == mapping[r][s] for s in common]))
                if agree > best_agree:
                    best_power, best_agree = p, agree
            if best_power is not None and best_agree >= 0.8:
                explained[r] = (best_power, best_agree)
        schema = CompositionSchema(
            base_relation=base, explained=explained, powers=powers,
            score=len(explained) / len(rels))
        if best is None or (len(explained), schema.score) > (
                len(best.explained), best.score):
            best = schema
    return best


def predict_composition(schema: CompositionSchema | None,
                        queries: list[Triple]) -> list[str | None]:
    if schema is None:
        return [None] * len(queries)
    out: list[str | None] = []
    for q in queries:
        if q.relation in schema.explained:
            power = schema.explained[q.relation][0]
            out.append(schema.powers[power].get(q.subject))
        else:
            out.append(None)
    return out


def make_tree_world(seed: int, n_entities: int = 63,
                    prefix: str = "t",
                    relations: tuple[str, ...] =
                    ("up1", "up2", "up3", "down_left")) -> World:
    """Binary-tree hierarchy family (experimenter-supplied).

    Heap indexing over shuffled names: relations are parent,
    grandparent, great-grandparent, and left child.  ``type``
    is depth (not used by the schemas here).
    """
    rng = np.random.default_rng(seed)
    names = [f"{prefix}{i}" for i in rng.permutation(n_entities)]
    parent = {names[p]: names[(p - 1) // 2]
              for p in range(1, n_entities)}

    def ancestor(entity: str, steps: int) -> str | None:
        for _ in range(steps):
            if entity not in parent:
                return None
            entity = parent[entity]
        return entity

    depth = {names[p]: int(np.floor(np.log2(p + 1)))
             for p in range(n_entities)}
    types = [Triple(e, "type", f"depth{depth[e]}") for e in names]
    task: list[Triple] = []
    for pos, entity in enumerate(names):
        for relation, steps in ((relations[0], 1),
                                (relations[1], 2),
                                (relations[2], 3)):
            anc = ancestor(entity, steps)
            if anc is not None:
                task.append(Triple(entity, relation, anc))
        left = 2 * pos + 1
        if left < n_entities:
            task.append(Triple(entity, relations[3], names[left]))
    return World("tree", names, list(relations), names, types, task)


# ---------------------------------------------------------------------------
# 2c. Schema selection by target-side scores
# ---------------------------------------------------------------------------


@dataclass
class SchemaChoice:
    chosen: str | None        # "block" | "cyclic" | "composition"
    scores: dict[str, float]
    predictions: list[str | None]
    coverage: float


def schema_scores(triples: list[Triple], entities: list[str],
                  seed: int = 0) -> dict[str, float]:
    partition = _discover(triples, entities, seed)
    cyclic = fit_cyclic(triples, entities)
    composition = fit_composition(triples, entities)
    return {
        "block_determinism": block_determinism(
            triples, partition.labels),
        "cyclic_consistency": cyclic.consistency if cyclic else 0.0,
        "composition_score": composition.score if composition else 0.0,
    }


def select_schema(triples: list[Triple], entities: list[str],
                  queries: list[Triple],
                  seed: int = 0) -> SchemaChoice:
    """Score block/cyclic/composition on observed data, choose one.

    Decision rule (declared, not tuned per family): cyclic if
    its edge consistency is >= 0.9; else composition if it
    explains at least half the relations; else block if block
    determinism is >= 0.5; else abstain on everything.
    """
    partition = _discover(triples, entities, seed)
    cyclic = fit_cyclic(triples, entities)
    composition = fit_composition(triples, entities)
    scores = {
        "block_determinism": block_determinism(
            triples, partition.labels),
        "cyclic_consistency": cyclic.consistency if cyclic else 0.0,
        "composition_score": composition.score if composition else 0.0,
    }
    if cyclic is not None and cyclic.consistency >= 0.9:
        chosen: str | None = "cyclic"
        predictions = predict_cyclic(cyclic, entities, queries)
    elif composition is not None and composition.score >= 0.5:
        chosen = "composition"
        predictions = predict_composition(composition, queries)
    elif scores["block_determinism"] >= 0.5:
        chosen = "block"
        predictions = [peer_predict(triples, partition.labels,
                                    q.subject, q.relation)[0]
                       for q in queries]
    else:
        chosen = None
        predictions = [None] * len(queries)
    coverage = float(np.mean([p is not None for p in predictions])) \
        if predictions else 0.0
    return SchemaChoice(chosen, scores, predictions, coverage)


def forced_schema_accuracy(schema: str, triples: list[Triple],
                           entities: list[str],
                           queries: list[Triple],
                           seed: int = 0) -> float:
    """Accuracy when a (possibly wrong) schema is forced."""
    if schema == "block":
        partition = _discover(triples, entities, seed)
        acc, _ = _peer_accuracy(triples, partition.labels, queries)
        return acc
    if schema == "cyclic":
        predictions = predict_cyclic(
            fit_cyclic(triples, entities), entities, queries)
    elif schema == "composition":
        predictions = predict_composition(
            fit_composition(triples, entities), queries)
    else:
        raise ValueError(schema)
    return float(np.mean([p == q.obj
                          for p, q in zip(predictions, queries)]))


# ---------------------------------------------------------------------------
# 3. Noisy-target gate, cleaning, margin abstention
# ---------------------------------------------------------------------------


def clean_triples(triples: list[Triple], entities: list[str],
                  seed: int = 0, iterations: int = 3
                  ) -> tuple[list[Triple], Partition]:
    """Iteratively drop triples contradicting their block mode.

    A triple is dropped only when its (block, relation) mode
    has support >= 2, so singleton cells are never cleaned
    away.  Returns the kept triples and the final partition.
    """
    current = list(triples)
    partition = _discover(current, entities, seed)
    for _ in range(iterations):
        groups: dict[tuple[int, str], Counter] = defaultdict(Counter)
        for t in current:
            groups[(partition.labels[t.subject], t.relation)][t.obj] += 1
        modes = {k: c.most_common(1)[0][0] for k, c in groups.items()}
        support = {k: c.most_common(1)[0][1]
                   for k, c in groups.items()}
        kept = [t for t in current
                if modes[(partition.labels[t.subject], t.relation)]
                == t.obj
                or support[(partition.labels[t.subject],
                            t.relation)] < 2]
        if len(kept) == len(current):
            break
        current = kept
        partition = _discover(current, entities, seed)
    return current, partition


def entity_margins(triples: list[Triple], labels: dict[str, int],
                   entities: list[str]) -> dict[str, float]:
    """Assignment margin: best minus runner-up block score.

    An entity's score for a block is matches minus mismatches
    of its observed profile against that block's modes.
    """
    groups: dict[tuple[int, str], Counter] = defaultdict(Counter)
    for t in triples:
        if t.subject in labels:
            groups[(labels[t.subject], t.relation)][t.obj] += 1
    modes = {k: c.most_common(1)[0][0] for k, c in groups.items()}
    prof = _profiles(triples, entities)
    blocks = sorted(set(labels.values()))
    out: dict[str, float] = {}
    for e in entities:
        scores = []
        for b in blocks:
            scores.append(sum(
                1 if modes.get((b, r)) == o else -1
                for r, o in prof[e].items() if (b, r) in modes))
        scores.sort(reverse=True)
        out[e] = float(scores[0] - scores[1]) if len(scores) > 1 \
            else float(scores[0] if scores else 0)
    return out


@dataclass
class NoisyTransferResult:
    predictions: list[str | None]
    applied: bool
    determinism: float
    coverage: float


def transfer_noisy(target_triples: list[Triple],
                   target_entities: list[str],
                   queries: list[Triple],
                   determinism_threshold: float = 0.5,
                   margin_threshold: float = -float("inf"),
                   clean: bool = False,
                   seed: int = 0) -> NoisyTransferResult:
    """Block-schema application with a swept gate + abstention.

    The determinism gate is measured on the raw target triples
    under the discovered partition.  Lowering it from round 1's
    0.8 recovers coverage under noise at an accuracy cost --
    the tradeoff is the measurement, not a free win.
    """
    if clean:
        observed, partition = clean_triples(
            target_triples, target_entities, seed=seed)
    else:
        observed = list(target_triples)
        partition = _discover(observed, target_entities, seed)
    determinism = block_determinism(target_triples, partition.labels)
    applied = determinism >= determinism_threshold
    margins = entity_margins(observed, partition.labels,
                             target_entities)
    predictions: list[str | None] = []
    for q in queries:
        if not applied or margins.get(q.subject, 0.0) \
                < margin_threshold:
            predictions.append(None)
        else:
            predictions.append(peer_predict(
                observed, partition.labels,
                q.subject, q.relation)[0])
    coverage = float(np.mean([p is not None for p in predictions])) \
        if predictions else 0.0
    return NoisyTransferResult(predictions, applied, determinism,
                               coverage)


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def run_autonomy2(seeds: int = 5) -> dict[str, dict[str, float]]:
    """All round-2 measurements, mean over seeds.  Synthetic only."""
    accum: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list))

    def record(section: str, metric: str, value: float) -> None:
        accum[section][metric].append(float(value))

    budgets = (36, 48, 64, 72, 96)
    for seed in range(seeds):
        world = make_group_shift_world(seed)
        train, test = _split(world.task, 48, 100 + seed)
        truth = _truth(world)

        # ---- 1. sparse discovery: random vs active, inference ----
        rng = np.random.default_rng(200 + seed)
        random_order = [train[i] for i in rng.permutation(len(train))]
        active_order = active_sparse_observation(
            train, world.entities, max(budgets), seed=seed)
        cover_orders = {
            frac: active_sparse_observation(
                train, world.entities, max(budgets), seed=seed,
                cover_frac=frac)
            for frac in (0.5, 1.0)}
        for budget in budgets:
            for label, order in (("random", random_order),
                                 ("active", active_order)):
                obs = order[:budget]
                eig = _discover(obs, world.entities, seed)
                record(f"sparse_{label}_eigengap_{budget}", "purity",
                       eig.purity(truth))
                record(f"sparse_{label}_eigengap_{budget}",
                       "pairwise_f1", pairwise_f1(eig.labels, truth))
                acc, cov = _peer_accuracy(obs, eig.labels, test)
                record(f"sparse_{label}_eigengap_{budget}",
                       "peer_acc", acc)
                con = sparse_partition(obs, world.entities, seed=seed)
                record(f"sparse_{label}_constraint_{budget}",
                       "purity", con.purity(truth))
                record(f"sparse_{label}_constraint_{budget}",
                       "pairwise_f1", pairwise_f1(con.labels, truth))
                acc, cov = _peer_accuracy(obs, con.labels, test)
                record(f"sparse_{label}_constraint_{budget}",
                       "peer_acc", acc)
                record(f"sparse_{label}_constraint_{budget}",
                       "coverage", cov)
                record(f"sparse_{label}_constraint_{budget}",
                       "k", con.k)
            for frac, order in cover_orders.items():
                obs = order[:budget]
                con = sparse_partition(obs, world.entities, seed=seed)
                acc, _ = _peer_accuracy(obs, con.labels, test)
                record(f"sparse_active_cover{frac}_{budget}",
                       "peer_acc", acc)

        # ---- 2. schema selection across three families ----------
        ring = make_ring_world(seed)
        ring_train, ring_test = _split(ring.task, 48, 500 + seed)
        tree = make_tree_world(seed)
        tree_train, tree_test = _split(tree.task, 40, 900 + seed)
        families = (
            ("group", world, train, test, "block"),
            ("ring", ring, ring_train, ring_test, "cyclic"),
            ("tree", tree, tree_train, tree_test, "composition"),
        )
        for name, fam, fam_train, fam_test, intended in families:
            choice = select_schema(fam_train, fam.entities,
                                   fam_test, seed=seed)
            record(f"schema_{name}", "chosen_correct",
                   float(choice.chosen == intended))
            record(f"schema_{name}", "accuracy", float(np.mean([
                p == q.obj
                for p, q in zip(choice.predictions, fam_test)])))
            record(f"schema_{name}", "coverage", choice.coverage)
            for metric, value in choice.scores.items():
                record(f"schema_{name}", metric, value)
            for forced in ("block", "cyclic", "composition"):
                record(f"schema_{name}", f"forced_{forced}_acc",
                       forced_schema_accuracy(
                           forced, fam_train, fam.entities,
                           fam_test, seed=seed))
            record(f"schema_{name}", "majority_acc",
                   _majority_accuracy(fam_train, fam_test))

        # ---- 2b. renamed tree: composed relations held out ------
        renamed_tree = make_tree_world(
            2000 + seed, prefix="z",
            relations=("alpha", "beta", "gamma", "delta"))
        base_rel, comp_rels = "alpha", ("beta", "gamma")
        rng = np.random.default_rng(2100 + seed)
        # Composed relations need a few support triples to be
        # identified as powers of the base; a relation name
        # never observed cannot be identified at all.
        tree_obs = [t for t in renamed_tree.task
                    if t.relation in (base_rel, "delta")]
        tree_queries = []
        for comp_rel in comp_rels:
            rel_triples = [t for t in renamed_tree.task
                           if t.relation == comp_rel]
            order = rng.permutation(len(rel_triples))
            tree_obs += [rel_triples[i]
                         for i in order[:len(rel_triples) // 2]]
            tree_queries += [rel_triples[i]
                             for i in order[len(rel_triples) // 2:]]
        comp = fit_composition(tree_obs, renamed_tree.entities)
        preds = predict_composition(comp, tree_queries)
        record("transfer_tree_renamed", "accuracy", float(np.mean([
            p == q.obj for p, q in zip(preds, tree_queries)])))
        record("transfer_tree_renamed", "coverage", float(np.mean([
            p is not None for p in preds])))
        record("transfer_tree_renamed", "base_is_alpha",
               float(comp is not None
                     and comp.base_relation == base_rel))
        record("transfer_tree_renamed", "majority_acc",
               _majority_accuracy(tree_obs, tree_queries))
        record("transfer_tree_renamed", "forced_block_acc",
               forced_schema_accuracy(
                   "block", tree_obs, renamed_tree.entities,
                   tree_queries, seed=seed))

        # ---- 3. noisy target: cleaning, gate sweep, margins -----
        target = _renamed_group_world(1000 + seed)
        t_train, t_test = _split(target.task, 60, 1100 + seed)
        for rate in (0.10, 0.25, 0.40):
            noisy = _noisy(t_train, target.objects, rate,
                           1300 + seed)
            for clean in (False, True):
                label = "clean" if clean else "raw"
                result = transfer_noisy(
                    noisy, target.entities, t_test,
                    determinism_threshold=0.0, clean=clean, seed=seed)
                record(f"noise_{rate}_{label}", "accuracy",
                       float(np.mean([
                           p == q.obj for p, q in
                           zip(result.predictions, t_test)])))
                record(f"noise_{rate}_{label}", "coverage",
                       result.coverage)
                record(f"noise_{rate}_{label}", "determinism",
                       result.determinism)
        noisy25 = _noisy(t_train, target.objects, 0.25, 1300 + seed)
        for threshold in (0.5, 0.65, 0.8):
            result = transfer_noisy(
                noisy25, target.entities, t_test,
                determinism_threshold=threshold, seed=seed)
            record(f"noise_gate_{threshold}", "applied",
                   float(result.applied))
            record(f"noise_gate_{threshold}", "accuracy",
                   float(np.mean([
                       p == q.obj for p, q in
                       zip(result.predictions, t_test)])))
            record(f"noise_gate_{threshold}", "coverage",
                   result.coverage)
        for margin in (1.0, 2.0, 3.0):
            # Gate disabled here to isolate the margin tradeoff;
            # with the 0.5 gate one seed abstains entirely.
            result = transfer_noisy(
                noisy25, target.entities, t_test,
                determinism_threshold=0.0,
                margin_threshold=margin, seed=seed)
            covered = [(p, q) for p, q in
                       zip(result.predictions, t_test)
                       if p is not None]
            record(f"noise_margin_{margin}", "accuracy",
                   float(np.mean([
                       p == q.obj for p, q in
                       zip(result.predictions, t_test)])))
            record(f"noise_margin_{margin}", "coverage",
                   result.coverage)
            record(f"noise_margin_{margin}", "conditional_acc",
                   float(np.mean([p == q.obj for p, q in covered]))
                   if covered else 0.0)

    return {section: {metric: float(np.mean(values))
                      for metric, values in metrics.items()}
            for section, metrics in accum.items()}


def format_autonomy2(results: dict[str, dict[str, float]],
                     seeds: int = 5) -> str:
    lines = [
        "Autonomy round 2: sparse discovery / schema selection / "
        "noisy gates",
        f"(mean over {seeds} seeds, synthetic families only; "
        "no AGI claim)",
        "",
    ]
    for section, metrics in results.items():
        lines.append(section)
        for metric, value in metrics.items():
            lines.append(f"  {metric}: {value:.3f}")
    return "\n".join(lines)
