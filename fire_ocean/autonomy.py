"""Autonomous structure discovery, schema transfer, self-improvement.

This module attacks the measured weak points recorded in the
generalization experiments, without claiming anything like AGI:

1. **Partition self-discovery.**  The earlier concept formation
   (reservoir-state k-means, k supplied) reached purity 0.525
   without a ``type`` prior -- chance-level peer transfer.  Here
   entities are compared by *relational profile* (which objects
   they take under which relations, agreement over co-observed
   relations) plus entity-graph adjacency, and the partition is
   recovered by spectral clustering with the block count chosen
   by eigengap.  No ``type`` triples, no supplied k, no names.
2. **Cross-domain schema transfer.**  What transfers is not
   names but an abstract schema: "entities form blocks and each
   relation's answer is determined by the block" (peer analogy),
   together with a measured *applicability check* -- block
   determinism on the target's own observed triples.  If the
   target does not satisfy the schema (e.g. the ring family),
   the system abstains instead of forcing the rule.  Zero-shot
   here means: no target type labels, no relation-name mapping,
   no target-specific training; the partition is discovered in
   the target from its observed triples.
3. **Self-improvement loop.**  An agent that predicts, scores
   its own uncertainty, chooses which pool queries to observe,
   periodically re-discovers its partition (candidate block
   counts scored by leave-one-out peer accuracy on observed
   data), rolls back a revision that validates worse, and
   detects distribution shift from its own prediction errors,
   forgetting pre-shift observations and re-discovering.
4. **Planning.**  Breadth-first search over transitions learned
   from observed triples (ring family), compared with a random
   walk.  The transition model is learned; the planner is a
   supplied algorithm, stated as such.

Honest scope: both structure families are deterministic
synthetic worlds supplied by the experimenter.  Relational
profile agreement is a strong signal exactly when the world is
block-deterministic; the ring family shows where it fails.
Nothing here measures real-world data, language, or open-ended
generality, and no AGI claim is made.  Fixture success and
real-environment validity remain separate questions.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from .generalization import (World, _split, make_group_shift_world,
                             make_ring_world)
from .graph import Triple
from .stage2 import kmeans


# ---------------------------------------------------------------------------
# 1. Partition self-discovery from relational structure
# ---------------------------------------------------------------------------


def entity_similarity(triples: list[Triple],
                      entities: list[str]) -> np.ndarray:
    """Pairwise entity similarity from observed triples only.

    Two signals, combined by max:
    - profile agreement: over relations observed for both
      entities, the fraction taking the same object, shrunk by
      co-observation count (one agreeing relation is weak
      evidence, several are strong);
    - adjacency: direct entity-entity edges plus common-neighbor
      Jaccard, for worlds where objects are themselves entities.
    """
    entities = sorted(entities)
    index = {e: i for i, e in enumerate(entities)}
    n = len(entities)
    relations = sorted({t.relation for t in triples})
    r_index = {r: i for i, r in enumerate(relations)}
    objects = sorted({t.obj for t in triples})
    o_index = {o: i for i, o in enumerate(objects)}

    # profile one-hot: entity x (relation, object)
    profile = np.zeros((n, len(relations) * max(1, len(objects))))
    observed = np.zeros((n, len(relations)))
    adjacency = np.zeros((n, n))
    for t in triples:
        if t.subject not in index:
            continue
        i = index[t.subject]
        profile[i, r_index[t.relation] * len(objects)
                + o_index[t.obj]] = 1.0
        observed[i, r_index[t.relation]] = 1.0
        if t.obj in index:
            j = index[t.obj]
            adjacency[i, j] = adjacency[j, i] = 1.0

    shared = profile @ profile.T          # shared (relation, object)
    co_observed = observed @ observed.T   # relations seen for both
    with np.errstate(invalid="ignore", divide="ignore"):
        agreement = np.where(co_observed > 0,
                             shared / np.maximum(co_observed, 1), 0.0)
    confidence = co_observed / (co_observed + 1.0)
    profile_sim = agreement * confidence

    common = adjacency @ adjacency.T
    degree = adjacency.sum(axis=1)
    union = degree[:, None] + degree[None, :] - common
    jaccard = np.where(union > 0, common / np.maximum(union, 1), 0.0)
    adjacency_sim = 0.5 * adjacency + 0.5 * jaccard

    similarity = np.maximum(profile_sim, adjacency_sim)
    np.fill_diagonal(similarity, 1.0)
    return similarity


@dataclass
class Partition:
    labels: dict[str, int]
    k: int
    eigenvalues: list[float] = field(default_factory=list)
    chosen_by: str = "eigengap"

    def purity(self, truth: dict[str, str]) -> float:
        by_block: dict[int, list[str]] = defaultdict(list)
        for entity, label in self.labels.items():
            if entity in truth:
                by_block[label].append(truth[entity])
        total = sum(len(v) for v in by_block.values())
        if not total:
            return 0.0
        return sum(Counter(v).most_common(1)[0][1]
                   for v in by_block.values()) / total


def _spectral_labels(similarity: np.ndarray, k: int,
                     seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    n = len(similarity)
    degree = similarity.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(degree, 1e-9))
    normalized = similarity * d_inv_sqrt[:, None] * d_inv_sqrt[None, :]
    laplacian = np.eye(n) - normalized
    values, vectors = np.linalg.eigh(laplacian)
    embedding = vectors[:, :k]
    norms = np.linalg.norm(embedding, axis=1, keepdims=True)
    embedding = embedding / np.maximum(norms, 1e-9)
    labels, _, _ = kmeans(embedding, k, seed=seed)
    return labels, values


def discover_partition(triples: list[Triple], entities: list[str],
                       k: int | None = None,
                       seed: int = 0) -> Partition:
    """Discover a latent entity partition from triples alone.

    With ``k=None`` the block count is chosen by the largest
    eigengap of the normalized Laplacian in k = 2..12 -- the
    count itself is not supplied.
    """
    entities = sorted(entities)
    similarity = entity_similarity(triples, entities)
    if k is not None:
        labels, values = _spectral_labels(similarity, k, seed)
        return Partition(dict(zip(entities, map(int, labels))), k,
                         [float(v) for v in values], "supplied_k")
    # Eigengap needs eigenvalues once; reuse for the chosen k.
    n = len(entities)
    degree = similarity.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(degree, 1e-9))
    laplacian = np.eye(n) - similarity * d_inv_sqrt[:, None] \
        * d_inv_sqrt[None, :]
    values = np.linalg.eigvalsh(laplacian)
    max_k = min(12, n - 1)
    gaps = {candidate: float(values[candidate] - values[candidate - 1])
            for candidate in range(2, max_k + 1)}
    chosen = max(gaps, key=lambda c: gaps[c])
    labels, _ = _spectral_labels(similarity, chosen, seed)
    return Partition(dict(zip(entities, map(int, labels))), chosen,
                     [float(v) for v in values], "eigengap")


def peer_votes(triples: list[Triple], labels: dict[str, int],
               subject: str, relation: str) -> Counter:
    """Objects voted by same-block peers (subject excluded)."""
    if subject not in labels:
        return Counter()
    block = labels[subject]
    return Counter(t.obj for t in triples
                   if t.subject != subject
                   and labels.get(t.subject) == block
                   and t.relation == relation)


def peer_predict(triples: list[Triple], labels: dict[str, int],
                 subject: str, relation: str
                 ) -> tuple[str | None, float]:
    """Peer-analogy prediction; abstains (None) on no votes/tie."""
    votes = peer_votes(triples, labels, subject, relation)
    if not votes:
        return None, 0.0
    ranked = votes.most_common()
    if len(ranked) > 1 and ranked[0][1] == ranked[1][1]:
        return None, ranked[0][1] / sum(votes.values())
    return ranked[0][0], ranked[0][1] / sum(votes.values())


def block_determinism(triples: list[Triple],
                      labels: dict[str, int]) -> float:
    """Fraction of triples matching their (block, relation) mode.

    1.0 when every relation's answer is a function of the block
    alone (the peer-analogy schema holds); near 1/block-size
    when answers vary within blocks (schema does not hold).
    """
    groups: dict[tuple[int, str], Counter] = defaultdict(Counter)
    total = 0
    for t in triples:
        if t.subject in labels:
            groups[(labels[t.subject], t.relation)][t.obj] += 1
            total += 1
    if not total:
        return 0.0
    return sum(c.most_common(1)[0][1] for c in groups.values()) / total


def assign_entity(support: list[Triple], triples: list[Triple],
                  labels: dict[str, int]) -> int | None:
    """Assign a new entity to a block from a few support triples.

    Similarity of the support profile to each labeled entity's
    profile, averaged per block.  Abstains when nothing matches.
    """
    if not support or not labels:
        return None
    entities = sorted(labels)
    all_entities = sorted(entities + [support[0].subject])
    similarity = entity_similarity(triples + support, all_entities)
    row = similarity[all_entities.index(support[0].subject)]
    row = np.array([row[all_entities.index(e)] for e in entities])
    per_block: dict[int, list[float]] = defaultdict(list)
    for entity, value in zip(entities, row):
        per_block[labels[entity]].append(float(value))
    scores = {block: float(np.mean(values))
              for block, values in per_block.items()}
    best = max(scores, key=lambda b: scores[b])
    return best if scores[best] > 0 else None


# ---------------------------------------------------------------------------
# 2. Cross-domain schema transfer with applicability check
# ---------------------------------------------------------------------------


@dataclass
class Schema:
    """Abstract, name-free structure extracted from a source domain."""
    block_deterministic: bool
    determinism: float
    n_blocks: int
    rule: str = ("entities form blocks; each relation's answer "
                 "is determined by the block (peer analogy)")


def extract_schema(triples: list[Triple],
                   entities: list[str]) -> Schema:
    partition = discover_partition(triples, entities)
    determinism = block_determinism(triples, partition.labels)
    return Schema(block_deterministic=determinism >= 0.8,
                  determinism=determinism, n_blocks=partition.k)


@dataclass
class TransferResult:
    predictions: list[str | None]
    applied: bool
    target_determinism: float
    target_blocks: int
    coverage: float


def transfer_schema(schema: Schema, target_triples: list[Triple],
                    target_entities: list[str],
                    queries: list[Triple],
                    determinism_threshold: float = 0.8
                    ) -> TransferResult:
    """Apply a source schema to a renamed target domain.

    No name mapping is used: the target partition is discovered
    from target triples, and the schema is applied only if the
    target itself satisfies block determinism.  Otherwise the
    system abstains on every query (negative-transfer guard).
    """
    partition = discover_partition(target_triples, target_entities)
    determinism = block_determinism(target_triples, partition.labels)
    applied = schema.block_deterministic \
        and determinism >= determinism_threshold
    predictions: list[str | None] = []
    for q in queries:
        if not applied:
            predictions.append(None)
        else:
            pred, _ = peer_predict(target_triples, partition.labels,
                                   q.subject, q.relation)
            predictions.append(pred)
    coverage = (sum(p is not None for p in predictions)
                / max(1, len(predictions)))
    return TransferResult(predictions, applied, determinism,
                          partition.k, coverage)


# ---------------------------------------------------------------------------
# 3. Self-improvement loop: uncertainty, active observation, revision,
#    rollback, shift detection
# ---------------------------------------------------------------------------


class SelfImprovingAgent:
    """Closed loop over a pool of observable triples.

    Predicts by peer analogy over a self-discovered partition
    (majority fallback), scores uncertainty from vote share and
    entity coverage, chooses pool queries to observe, revises
    the partition by validation-scored candidate block counts
    with rollback, and forgets pre-shift data when its own
    recent prediction error spikes.
    """

    def __init__(self, entities: list[str], seed: int = 0,
                 adapt_to_shift: bool = True,
                 revise: bool = True) -> None:
        self.entities = sorted(entities)
        self.seed = seed
        self.adapt_to_shift = adapt_to_shift
        self.revise_enabled = revise
        self.observed: list[Triple] = []
        self.partition: Partition | None = None
        self.best_validation: float = -1.0
        self.rollbacks = 0
        self.shifts_detected = 0
        self._recent_errors: deque[int] = deque(maxlen=12)
        self._since_shift_check = 0
        self._trusted_partition = False

    # -- prediction ----------------------------------------------------
    def predict(self, subject: str, relation: str
                ) -> tuple[str | None, float]:
        if self.partition is not None:
            pred, share = peer_predict(
                self.observed, self.partition.labels, subject, relation)
            if pred is not None:
                return pred, share
        votes = Counter(t.obj for t in self.observed
                        if t.relation == relation)
        if votes:
            top, count = votes.most_common(1)[0]
            return top, count / sum(votes.values()) * 0.5
        return None, 0.0

    def uncertainty(self, subject: str, relation: str) -> float:
        if self.partition is None:
            return 1.0
        votes = peer_votes(self.observed, self.partition.labels,
                           subject, relation)
        entity_obs = sum(1 for t in self.observed
                         if t.subject == subject)
        coverage_bonus = 1.0 / (1.0 + entity_obs)
        if not votes:
            return 1.0 + coverage_bonus
        share = votes.most_common(1)[0][1] / sum(votes.values())
        return (1.0 - share) + 0.5 * coverage_bonus

    def accuracy(self, test: list[Triple]) -> float:
        if not test:
            return 0.0
        return float(np.mean([
            self.predict(t.subject, t.relation)[0] == t.obj
            for t in test]))

    # -- structure revision with validation + rollback -----------------
    def _validation_score(self, labels: dict[str, int]) -> float:
        """Leave-one-out peer accuracy on observed triples."""
        if not self.observed:
            return 0.0
        correct = 0
        for t in self.observed:
            pred, _ = peer_predict(self.observed, labels,
                                   t.subject, t.relation)
            correct += pred == t.obj
        return correct / len(self.observed)

    def revise(self) -> None:
        if not self.observed:
            return
        if self._trusted_partition and self.partition is not None:
            # A partition that validated strongly before a shift
            # may still be the right grouping even when the
            # relation mapping changed.  Keep it while new data
            # remains block-deterministic under it; drop trust
            # if the grouping itself stops explaining the data.
            if len(self.observed) >= 24 and block_determinism(
                    self.observed, self.partition.labels) < 0.7:
                self._trusted_partition = False
            elif len(self.observed) < 80:
                self.best_validation = self._validation_score(
                    self.partition.labels)
                return
        if not self.revise_enabled and self.partition is not None:
            return
        candidates = [discover_partition(self.observed, self.entities,
                                         seed=self.seed)]
        auto_k = candidates[0].k
        for k in (auto_k - 1, auto_k + 1):
            if 2 <= k <= min(12, len(self.entities) - 1):
                candidates.append(discover_partition(
                    self.observed, self.entities, k=k, seed=self.seed))
        scored = [(self._validation_score(c.labels), c)
                  for c in candidates]
        best_score, best = max(scored, key=lambda pair: pair[0])
        if self.partition is not None:
            # Compare on the *same* observed set: validation
            # scores across different data amounts are not
            # comparable, and comparing them locks in whatever
            # sparse-data partition happened to score first.
            current_score = self._validation_score(
                self.partition.labels)
            if best_score < current_score - 0.02:
                # Revision validates worse than the structure it
                # would replace: roll back (keep old partition).
                self.rollbacks += 1
                self.best_validation = current_score
                return
        self.partition = best
        self.best_validation = best_score
        if best_score >= 0.8:
            self._trusted_partition = True

    # -- observation with shift detection ------------------------------
    def observe(self, triples: list[Triple]) -> None:
        for t in triples:
            # Actively selected queries are the hardest ones, so
            # their raw error rate is biased upward.  Shift
            # evidence is narrower: a new observation flatly
            # contradicting an established (block, relation)
            # mode backed by several peers, repeatedly.
            if self.partition is not None \
                    and self.best_validation >= 0.8 \
                    and self._since_shift_check >= 40:
                votes = peer_votes(self.observed,
                                   self.partition.labels,
                                   t.subject, t.relation)
                if votes and sum(votes.values()) >= 3:
                    top, count = votes.most_common(1)[0]
                    if count / sum(votes.values()) >= 0.8:
                        self._recent_errors.append(
                            int(t.obj != top))
            self.observed.append(t)
            self._since_shift_check += 1
            if self.adapt_to_shift and len(self._recent_errors) >= 10 \
                    and np.mean(self._recent_errors) >= 0.8:
                # Own errors say the world changed: forget all but
                # the most recent observations and re-discover.
                self.observed = self.observed[-12:]
                # Keep the (trusted) grouping; forget the stale
                # relation mapping carried by old triples.
                self.best_validation = -1.0
                self._recent_errors.clear()
                self._since_shift_check = 0
                self.shifts_detected += 1
        self.revise()

    def select(self, pool: list[Triple], count: int,
               strategy: str = "active",
               rng: np.random.Generator | None = None
               ) -> list[Triple]:
        if strategy == "random":
            rng = rng or np.random.default_rng(self.seed)
            idx = rng.permutation(len(pool))[:count]
            return [pool[i] for i in idx]
        ranked = sorted(
            pool,
            key=lambda t: (-self.uncertainty(t.subject, t.relation),
                           t.subject, t.relation))
        return ranked[:count]


# ---------------------------------------------------------------------------
# 4. Planning over learned transitions
# ---------------------------------------------------------------------------


def learn_transitions(triples: list[Triple],
                      entities: list[str]
                      ) -> dict[tuple[str, str], str]:
    entity_set = set(entities)
    return {(t.subject, t.relation): t.obj for t in triples
            if t.subject in entity_set and t.obj in entity_set}


def plan(transitions: dict[tuple[str, str], str], start: str,
         goal: str, max_depth: int = 64) -> list[str] | None:
    """BFS action sequence from start to goal (supplied planner)."""
    if start == goal:
        return []
    actions: dict[str, list[str]] = defaultdict(list)
    for (state, action) in transitions:
        actions[state].append(action)
    queue: deque[tuple[str, list[str]]] = deque([(start, [])])
    seen = {start}
    while queue:
        state, path = queue.popleft()
        if len(path) >= max_depth:
            continue
        for action in sorted(actions[state]):
            nxt = transitions[(state, action)]
            if nxt == goal:
                return path + [action]
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, path + [action]))
    return None


def execute_plan(transitions: dict[tuple[str, str], str], start: str,
                 actions: list[str]) -> str | None:
    state = start
    for action in actions:
        nxt = transitions.get((state, action))
        if nxt is None:
            return None
        state = nxt
    return state


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------


def _truth(world: World) -> dict[str, str]:
    return {t.subject: t.obj for t in world.type_triples}


def _peer_accuracy(train: list[Triple], labels: dict[str, int],
                   test: list[Triple]) -> tuple[float, float]:
    correct = covered = 0
    for t in test:
        pred, _ = peer_predict(train, labels, t.subject, t.relation)
        covered += pred is not None
        correct += pred == t.obj
    return correct / len(test), covered / len(test)


def _majority_accuracy(train: list[Triple],
                       test: list[Triple]) -> float:
    per_relation: dict[str, Counter] = defaultdict(Counter)
    for t in train:
        per_relation[t.relation][t.obj] += 1
    return float(np.mean([
        per_relation[t.relation].most_common(1)[0][0] == t.obj
        if per_relation[t.relation] else False for t in test]))


def _noisy(triples: list[Triple], objects: list[str], rate: float,
           seed: int) -> list[Triple]:
    rng = np.random.default_rng(seed)
    out = []
    for t in triples:
        if rng.random() < rate:
            choices = [o for o in objects if o != t.obj]
            out.append(Triple(t.subject, t.relation,
                              choices[int(rng.integers(len(choices)))]))
        else:
            out.append(t)
    return out


def _renamed_group_world(seed: int) -> World:
    """Different size/groups/offsets and every name replaced."""
    world = make_group_shift_world(
        seed, n_entities=60, n_groups=5, offsets=(0, 2, 3, 4),
        prefix="x", relations=("alpha", "beta", "gamma", "delta"))
    obj_map = {f"g{i}": f"zone_{i}" for i in range(5)}
    types = [Triple(t.subject, "kind", obj_map[t.obj])
             for t in world.type_triples]
    task = [Triple(t.subject, t.relation, obj_map[t.obj])
            for t in world.task]
    return World("group_shift_renamed", world.entities,
                 world.relations, [obj_map[o] for o in world.objects],
                 types, task)


def run_autonomy(seeds: int = 5) -> dict[str, dict[str, float]]:
    """All measurements, mean over seeds.  Synthetic families only."""
    accum: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list))

    def record(section: str, metric: str, value: float) -> None:
        accum[section][metric].append(float(value))

    for seed in range(seeds):
        # ---- 1. partition self-discovery --------------------------
        world = make_group_shift_world(seed)
        train, test = _split(world.task, 48, 100 + seed)
        truth = _truth(world)
        supplied = {e: sorted(set(truth.values())).index(truth[e])
                    for e in world.entities}
        acc, _ = _peer_accuracy(train, supplied, test)
        record("discovery_group", "supplied_type_peer_acc", acc)
        rng = np.random.default_rng(900 + seed)
        random_labels = {e: int(rng.integers(6))
                         for e in world.entities}
        record("discovery_group", "random_partition_purity",
               Partition(random_labels, 6).purity(truth))
        acc, _ = _peer_accuracy(train, random_labels, test)
        record("discovery_group", "random_partition_peer_acc", acc)
        record("discovery_group", "majority_acc",
               _majority_accuracy(train, test))
        part = discover_partition(train, world.entities, seed=seed)
        record("discovery_group", "self_discovered_purity",
               part.purity(truth))
        record("discovery_group", "self_discovered_k", part.k)
        acc, cov = _peer_accuracy(train, part.labels, test)
        record("discovery_group", "self_discovered_peer_acc", acc)
        record("discovery_group", "self_discovered_coverage", cov)
        record("discovery_group", "determinism",
               block_determinism(train, part.labels))
        # sparse budgets + noise robustness
        shuffled = [train[i] for i in
                    np.random.default_rng(200 + seed)
                    .permutation(len(train))]
        for budget in (48, 96):
            sub = shuffled[:budget]
            p = discover_partition(sub, world.entities, seed=seed)
            record(f"discovery_group_budget_{budget}", "purity",
                   p.purity(truth))
            acc, _ = _peer_accuracy(sub, p.labels, test)
            record(f"discovery_group_budget_{budget}", "peer_acc", acc)
        for rate in (0.10, 0.25):
            noisy_train = _noisy(train, world.objects, rate, 300 + seed)
            p = discover_partition(noisy_train, world.entities,
                                   seed=seed)
            record(f"discovery_group_noise_{rate}", "purity",
                   p.purity(truth))
            acc, _ = _peer_accuracy(noisy_train, p.labels, test)
            record(f"discovery_group_noise_{rate}", "peer_acc", acc)
            record(f"discovery_group_noise_{rate}", "determinism",
                   block_determinism(noisy_train, p.labels))
        # ring: where the block schema does not hold
        ring = make_ring_world(seed)
        train_r, test_r = _split(ring.task, 48, 500 + seed)
        part_r = discover_partition(train_r, ring.entities, seed=seed)
        record("discovery_ring", "self_discovered_purity",
               part_r.purity(_truth(ring)))
        record("discovery_ring", "self_discovered_k", part_r.k)
        acc, cov = _peer_accuracy(train_r, part_r.labels, test_r)
        record("discovery_ring", "forced_peer_acc", acc)
        record("discovery_ring", "determinism",
               block_determinism(train_r, part_r.labels))

        # ---- 2. cross-domain schema transfer ----------------------
        schema = extract_schema(train, world.entities)
        record("transfer", "source_determinism", schema.determinism)
        target = _renamed_group_world(1000 + seed)
        t_train, t_test = _split(target.task, 60, 1100 + seed)
        result = transfer_schema(schema, t_train, target.entities,
                                 t_test)
        record("transfer_renamed", "applied", float(result.applied))
        record("transfer_renamed", "target_determinism",
               result.target_determinism)
        record("transfer_renamed", "target_blocks",
               result.target_blocks)
        record("transfer_renamed", "coverage", result.coverage)
        record("transfer_renamed", "accuracy", float(np.mean([
            p == t.obj for p, t in zip(result.predictions, t_test)])))
        record("transfer_renamed", "majority_acc",
               _majority_accuracy(t_train, t_test))
        # unseen target entities, one support triple each
        rng = np.random.default_rng(1200 + seed)
        entities = list(target.entities)
        rng.shuffle(entities)
        held = set(entities[:12])
        base = [t for t in target.task if t.subject not in held]
        held_task = [t for t in target.task if t.subject in held]
        part_t = discover_partition(base, sorted(set(target.entities)
                                                 - held), seed=seed)
        support: dict[str, Triple] = {}
        for t in held_task:
            support.setdefault(t.subject, t)
        labels = dict(part_t.labels)
        assigned = 0
        for entity, sup in support.items():
            block = assign_entity([sup], base, part_t.labels)
            if block is not None:
                labels[entity] = block
                assigned += 1
        queries = [t for t in held_task if t != support[t.subject]]
        acc, cov = _peer_accuracy(base, labels, queries)
        record("transfer_unseen_entities_1support", "assigned_frac",
               assigned / len(support))
        record("transfer_unseen_entities_1support", "accuracy", acc)
        record("transfer_unseen_entities_1support", "coverage", cov)
        record("transfer_unseen_entities_1support", "majority_acc",
               _majority_accuracy(base, queries))
        # negative transfer: ring target must be refused
        neg = transfer_schema(schema, train_r, ring.entities, test_r)
        record("transfer_ring_negative", "applied",
               float(neg.applied))
        record("transfer_ring_negative", "coverage", neg.coverage)
        record("transfer_ring_negative", "target_determinism",
               neg.target_determinism)
        # noisy target: gate behavior
        noisy_target = _noisy(t_train, target.objects, 0.25,
                              1300 + seed)
        noisy_result = transfer_schema(schema, noisy_target,
                                       target.entities, t_test)
        record("transfer_noisy25", "applied",
               float(noisy_result.applied))
        record("transfer_noisy25", "target_determinism",
               noisy_result.target_determinism)
        record("transfer_noisy25", "accuracy", float(np.mean([
            p == t.obj
            for p, t in zip(noisy_result.predictions, t_test)])))

        # ---- 3. self-improvement loop -----------------------------
        for strategy, revise, adapt, label in (
                ("active", True, True, "active_revise"),
                ("random", True, True, "random_revise"),
                ("active", False, True, "active_fixed_structure")):
            agent = SelfImprovingAgent(world.entities, seed=seed,
                                       revise=revise)
            pool = list(train)
            rng = np.random.default_rng(1400 + seed)
            initial = agent.select(pool, 24, "random", rng)
            agent.observe(initial)
            pool = [t for t in pool if t not in initial]
            record(f"loop_{label}", "acc_at_24", agent.accuracy(test))
            budget = 24
            while budget < 120 and pool:
                chosen = agent.select(pool, 8, strategy, rng)
                agent.observe(chosen)
                pool = [t for t in pool if t not in chosen]
                budget += len(chosen)
                if budget in (48, 72, 96, 120):
                    record(f"loop_{label}", f"acc_at_{budget}",
                           agent.accuracy(test))
            record(f"loop_{label}", "rollbacks", agent.rollbacks)
        # distribution shift: relation offsets rotate by one group
        shifted_task = []
        group_of = {e: int(truth[e][1:]) for e in world.entities}
        offsets = (0, 1, 3, 4)
        for t in world.task:
            j = world.relations.index(t.relation)
            shifted_task.append(Triple(
                t.subject, t.relation,
                f"g{(group_of[t.subject] + offsets[j] + 1) % 6}"))
        shifted_train, shifted_test = _split(shifted_task, 48,
                                             1500 + seed)
        for adapt, label in ((True, "shift_adapt"),
                             (False, "shift_no_adapt")):
            agent = SelfImprovingAgent(world.entities, seed=seed,
                                       adapt_to_shift=adapt)
            agent.observe(train[:120])
            record(f"loop_{label}", "acc_before_shift",
                   agent.accuracy(test))
            pool = list(shifted_train)
            rng = np.random.default_rng(1600 + seed)
            budget = 0
            while budget < 64 and pool:
                chosen = agent.select(pool, 8, "active", rng)
                agent.observe(chosen)
                pool = [t for t in pool if t not in chosen]
                budget += len(chosen)
                if budget in (16, 32, 64):
                    record(f"loop_{label}", f"acc_after_{budget}",
                           agent.accuracy(shifted_test))
            record(f"loop_{label}", "shifts_detected",
                   agent.shifts_detected)

        # ---- 4. planning over learned ring transitions ------------
        transitions = learn_transitions(train_r, ring.entities)
        rng = np.random.default_rng(1700 + seed)
        pairs = [(ring.entities[int(rng.integers(len(ring.entities)))],
                  ring.entities[int(rng.integers(len(ring.entities)))])
                 for _ in range(40)]
        successes, lengths, random_success, random_lengths = [], [], [], []
        actions_by_state: dict[str, list[str]] = defaultdict(list)
        for (state, action) in transitions:
            actions_by_state[state].append(action)
        for start, goal in pairs:
            path = plan(transitions, start, goal)
            ok = path is not None and \
                execute_plan(transitions, start, path) == goal
            successes.append(float(ok))
            if ok:
                lengths.append(len(path))
            state, steps = start, 0
            while state != goal and steps < 200 \
                    and actions_by_state[state]:
                action = actions_by_state[state][
                    int(rng.integers(len(actions_by_state[state])))]
                state = transitions[(state, action)]
                steps += 1
            random_success.append(float(state == goal))
            random_lengths.append(steps)
        record("planning_ring", "bfs_success", float(np.mean(successes)))
        record("planning_ring", "bfs_mean_length",
               float(np.mean(lengths)) if lengths else 0.0)
        record("planning_ring", "random_walk_success",
               float(np.mean(random_success)))
        record("planning_ring", "random_walk_mean_steps_capped200",
               float(np.mean(random_lengths)))

    return {section: {metric: float(np.mean(values))
                      for metric, values in metrics.items()}
            for section, metrics in accum.items()}


def format_autonomy(results: dict[str, dict[str, float]],
                    seeds: int = 5) -> str:
    lines = [
        "Autonomous structure discovery / transfer / self-improvement",
        f"(mean over {seeds} seeds, synthetic families only; "
        "no AGI claim)",
        "",
    ]
    for section, metrics in results.items():
        lines.append(section)
        for metric, value in metrics.items():
            lines.append(f"  {metric}: {value:.3f}")
    return "\n".join(lines)
