"""Generalization / transfer measurements (not a generality proof).

Question: how far does Fire Ocean's learning carry beyond the
exact triples it observed -- unseen combinations, unseen
entities, an unseen relation with a few support examples, a
structurally different domain -- and how much of that is carried
by human-supplied prior structure (``type`` triples, the peer
relation name, the hand-designed symbolic analogy rule) rather
than by the reservoir readout?

Two synthetic structure families, both experimenter-designed:

- ``group_shift``: entities in latent groups; each relation maps
  an entity to the canonical object of a shifted group.  ``type``
  triples reveal the group.
- ``ring``: entities on a ring; relations are step +1 / +2 / -1 /
  opposite, answers are other entities; ``type`` is the sector.

Methods compared on identical splits: majority, peer-vote
(symbolic analogy over shared ``type``), trajectory kNN
(zero-weight), reservoir readout, and a context-ridge baseline
(ridge on context+relation hash embeddings, no reservoir --
substrate ablation).  Ablations remove or shuffle the ``type``
prior.  Chance level is reported per family.

Honest scope, stated up front: both families are deterministic
synthetic structures supplied by the experimenter; entity and
relation names are arbitrary hash inputs (no semantic prior is
used or tested); there is no mechanism for zero-shot transfer
to a new domain with new entities/relations/output space, so
cross-domain measurement is adaptation speed from scratch, not
transfer.  Nothing here demonstrates general learning ability
in the open-ended sense, and AGI arrival is not judged.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .encoding import HashEmbedder
from .graph import Triple
from .model import FireOcean


# ---------------------------------------------------------------------------
# Synthetic structure families (experimenter-supplied structure)
# ---------------------------------------------------------------------------


@dataclass
class World:
    family: str
    entities: list[str]
    relations: list[str]
    objects: list[str]
    type_triples: list[Triple]
    task: list[Triple]

    @property
    def chance(self) -> float:
        return 1.0 / len(self.objects)


def make_group_shift_world(seed: int, n_entities: int = 48,
                           n_groups: int = 6,
                           offsets: tuple[int, ...] = (0, 1, 3, 4),
                           prefix: str = "e",
                           relations: tuple[str, ...] =
                           ("r0", "r1", "r2", "r3")) -> World:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_entities)
    group = {f"{prefix}{i}": int(perm[i] % n_groups)
             for i in range(n_entities)}
    objects = [f"g{i}" for i in range(n_groups)]
    types = [Triple(s, "type", objects[group[s]]) for s in group]
    task = [Triple(s, relations[j],
                   objects[(group[s] + offsets[j]) % n_groups])
            for s in group for j in range(len(relations))]
    return World("group_shift", list(group), list(relations),
                 objects, types, task)


def make_ring_world(seed: int, n_entities: int = 48,
                    n_sectors: int = 6) -> World:
    rng = np.random.default_rng(seed)
    order = [f"n{i}" for i in rng.permutation(n_entities)]
    # order[position] = entity; answers are ring neighbours.
    steps = {"step1": 1, "step2": 2, "back1": -1,
             "opposite": n_entities // 2}
    sector_size = n_entities // n_sectors
    types = [Triple(entity, "type", f"sector{pos // sector_size}")
             for pos, entity in enumerate(order)]
    task = [Triple(entity, relation,
                   order[(pos + step) % n_entities])
            for pos, entity in enumerate(order)
            for relation, step in steps.items()]
    return World("ring", order, list(steps), list(order), types, task)


# ---------------------------------------------------------------------------
# Methods
# ---------------------------------------------------------------------------


def _majority_accuracy(train: list[Triple], test: list[Triple]) -> float:
    if not train:
        return 0.0
    per_relation: dict[str, Counter] = {}
    for t in train:
        per_relation.setdefault(t.relation, Counter())[t.obj] += 1
    overall = Counter(t.obj for t in train).most_common(1)[0][0]
    correct = 0
    for t in test:
        counter = per_relation.get(t.relation)
        pred = counter.most_common(1)[0][0] if counter else overall
        correct += pred == t.obj
    return correct / len(test)


def _build(train: list[Triple], types: list[Triple],
           objects: list[str], seed: int,
           n_per_block: int = 96) -> FireOcean:
    model = FireOcean(n_per_block=n_per_block, seed=seed)
    if types:
        model.observe(types)
    if train:
        model.observe(train)
        model.train_readout(train, entities=objects)
    return model


def _symbolic_accuracy(model: FireOcean, test: list[Triple],
                       peer_relation: str = "type") -> float:
    return float(np.mean([
        model.predict_symbolic(t.subject, t.relation,
                               peer_relation=peer_relation)[0] == t.obj
        for t in test]))


def _trajectory_accuracy(model: FireOcean, train: list[Triple],
                         test: list[Triple], k: int = 5) -> float:
    correct = 0
    for t in test:
        try:
            pred, _ = model.predict_trajectory(
                t.subject, t.relation, train, k=k)
        except ValueError:
            continue
        correct += pred == t.obj
    return correct / len(test)


def _context_ridge_accuracy(train: list[Triple], types: list[Triple],
                            test: list[Triple],
                            objects: list[str],
                            embed_dim: int = 32,
                            alpha: float = 1.0) -> float:
    """Ridge on [context embedding; relation embedding], no reservoir.

    Context = mean embedding of the subject's observed objects
    (type + train triples, excluding the queried triple itself),
    mirroring the readout's context without the substrate.
    """
    embedder = HashEmbedder(embed_dim)
    observed: dict[str, list[Triple]] = {}
    for t in list(types) + list(train):
        observed.setdefault(t.subject, []).append(t)

    def features(subject: str, relation: str,
                 exclude: Triple | None = None) -> np.ndarray:
        vecs = [embedder.embed("o:" + t.obj)
                for t in observed.get(subject, [])
                if exclude is None or t != exclude]
        context = (np.mean(vecs, axis=0) if vecs
                   else embedder.embed("s:" + subject))
        return np.concatenate([context, embedder.embed("r:" + relation)])

    index = {o: i for i, o in enumerate(objects)}
    X = np.array([features(t.subject, t.relation, exclude=t)
                  for t in train])
    Y = np.zeros((len(train), len(objects)))
    for i, t in enumerate(train):
        Y[i, index[t.obj]] = 1.0
    weights = np.linalg.solve(
        X.T @ X + alpha * np.eye(X.shape[1]), X.T @ Y)
    correct = 0
    for t in test:
        scores = features(t.subject, t.relation) @ weights
        correct += objects[int(np.argmax(scores))] == t.obj
    return correct / len(test)


def _shuffled_types(world: World) -> list[Triple]:
    objects = sorted({t.obj for t in world.type_triples})
    return [Triple(t.subject, "type",
                   objects[(objects.index(t.obj) + 1) % len(objects)])
            for t in world.type_triples]


# ---------------------------------------------------------------------------
# Experiment conditions
# ---------------------------------------------------------------------------


@dataclass
class GeneralizationResult:
    # condition -> method -> mean accuracy over seeds
    scores: dict[str, dict[str, float]] = field(default_factory=dict)
    chance: dict[str, float] = field(default_factory=dict)
    seeds: int = 0


def _split(task: list[Triple], n_test: int,
           seed: int) -> tuple[list[Triple], list[Triple]]:
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(task))
    test = [task[i] for i in idx[:n_test]]
    train = [task[i] for i in idx[n_test:]]
    return train, test


def run_generalization(seeds: int = 5,
                       budgets: tuple[int, ...] = (12, 24, 48, 96, 144),
                       support_sizes: tuple[int, ...] = (0, 6, 12, 24),
                       n_per_block: int = 96) -> GeneralizationResult:
    """Measure transfer/generalization conditions over ``seeds``.

    Conditions (group_shift unless noted): unseen combinations,
    unseen entities (type given / withheld / shuffled), unseen
    relation with k support examples, learning curve over train
    budgets, and ring-family unseen combinations (adaptation to
    a different structure from scratch).  Zero-shot cross-domain
    transfer is not measured because no such mechanism exists:
    a new domain has new entities, relations and output space.
    """
    accum: dict[str, dict[str, list[float]]] = {}

    def record(condition: str, method: str, value: float) -> None:
        accum.setdefault(condition, {}).setdefault(method, []).append(value)

    chance: dict[str, float] = {}
    for seed in range(seeds):
        world = make_group_shift_world(seed)
        chance["group_shift"] = world.chance
        train, test = _split(world.task, 48, 100 + seed)

        # -- unseen combinations -------------------------------------
        model = _build(train, world.type_triples, world.objects,
                       seed, n_per_block)
        cond = "unseen_combinations"
        record(cond, "majority", _majority_accuracy(train, test))
        record(cond, "peer_vote_symbolic",
               _symbolic_accuracy(model, test))
        record(cond, "trajectory_knn",
               _trajectory_accuracy(model, train, test))
        record(cond, "readout", model.accuracy(test))
        record(cond, "context_ridge_no_reservoir",
               _context_ridge_accuracy(train, world.type_triples,
                                       test, world.objects))
        # Minimal prior: no type triples at all.  Concepts must be
        # formed from observed task triples alone (k = true group
        # count, itself a supplied prior), then peer-vote by
        # concept.  predict_symbolic excludes inferred triples by
        # design, so the vote is done explicitly here.
        bare = _build(train, [], world.objects, seed, n_per_block)
        concepts = bare.form_concepts(
            world.entities, world.relations,
            k=len(world.objects), seed=seed)
        type_of = {t.subject: t.obj for t in world.type_triples}
        by_concept: dict[str, list[str]] = {}
        for entity, concept in concepts.items():
            by_concept.setdefault(concept, []).append(type_of[entity])
        purity = sum(Counter(labels).most_common(1)[0][1]
                     for labels in by_concept.values()) / len(concepts)
        record("concept_formation_no_type_prior", "purity", purity)
        correct = 0
        for t in test:
            peers = {e for e, c in concepts.items()
                     if c == concepts[t.subject] and e != t.subject}
            votes = Counter(x.obj for x in train
                            if x.subject in peers
                            and x.relation == t.relation)
            pred = votes.most_common(1)[0][0] if votes else None
            correct += pred == t.obj
        record(cond, "concept_peer_no_type_prior",
               correct / len(test))

        # -- learning curve (unseen combinations, train budget) -----
        rng = np.random.default_rng(200 + seed)
        shuffled_train = [train[i] for i in rng.permutation(len(train))]
        for budget in budgets:
            subset = shuffled_train[:budget]
            curve_model = _build(subset, world.type_triples,
                                 world.objects, seed, n_per_block)
            cond = f"learning_curve_{budget}"
            record(cond, "majority", _majority_accuracy(subset, test))
            record(cond, "peer_vote_symbolic",
                   _symbolic_accuracy(curve_model, test))
            record(cond, "readout", curve_model.accuracy(test))

        # -- unseen entities -----------------------------------------
        rng = np.random.default_rng(300 + seed)
        entities = list(world.entities)
        rng.shuffle(entities)
        held = set(entities[:12])
        train_e = [t for t in world.task if t.subject not in held]
        test_e = [t for t in world.task if t.subject in held]
        cond = "unseen_entities"
        full = _build(train_e, world.type_triples, world.objects,
                      seed, n_per_block)
        record(cond, "majority", _majority_accuracy(train_e, test_e))
        record(cond, "peer_vote_symbolic",
               _symbolic_accuracy(full, test_e))
        record(cond, "readout", full.accuracy(test_e))
        record(cond, "context_ridge_no_reservoir",
               _context_ridge_accuracy(train_e, world.type_triples,
                                       test_e, world.objects))
        no_type = _build(train_e, [], world.objects, seed, n_per_block)
        record(cond, "peer_vote_no_type_prior",
               _symbolic_accuracy(no_type, test_e))
        record(cond, "readout_no_type_prior", no_type.accuracy(test_e))
        shuffled = _build(train_e, _shuffled_types(world),
                          world.objects, seed, n_per_block)
        record(cond, "peer_vote_shuffled_type",
               _symbolic_accuracy(shuffled, test_e))
        record(cond, "readout_shuffled_type", shuffled.accuracy(test_e))
        # Wrong peer-relation name: the symbolic rule needs the
        # experimenter to name which relation defines peers.
        record(cond, "peer_vote_wrong_peer_relation",
               _symbolic_accuracy(full, test_e, peer_relation="kind"))

        # -- unseen relation with k support examples ------------------
        held_relation = world.relations[-1]
        base_train = [t for t in world.task
                      if t.relation != held_relation]
        relation_task = [t for t in world.task
                         if t.relation == held_relation]
        rng = np.random.default_rng(400 + seed)
        order = rng.permutation(len(relation_task))
        relation_test = [relation_task[i] for i in order[24:]]
        support_pool = [relation_task[i] for i in order[:24]]
        for k in support_sizes:
            support = support_pool[:k]
            train_r = base_train + support
            rel_model = _build(train_r, world.type_triples,
                               world.objects, seed, n_per_block)
            cond = f"unseen_relation_support_{k}"
            record(cond, "majority",
                   _majority_accuracy(train_r, relation_test))
            record(cond, "peer_vote_symbolic",
                   _symbolic_accuracy(rel_model, relation_test))
            record(cond, "readout", rel_model.accuracy(relation_test))

        # -- different structure family, from scratch -----------------
        ring = make_ring_world(seed)
        chance["ring"] = ring.chance
        train_ring, test_ring = _split(ring.task, 48, 500 + seed)
        ring_model = _build(train_ring, ring.type_triples,
                            ring.objects, seed, n_per_block)
        cond = "ring_unseen_combinations"
        record(cond, "majority", _majority_accuracy(train_ring, test_ring))
        record(cond, "peer_vote_symbolic",
               _symbolic_accuracy(ring_model, test_ring))
        record(cond, "readout", ring_model.accuracy(test_ring))
        record(cond, "context_ridge_no_reservoir",
               _context_ridge_accuracy(train_ring, ring.type_triples,
                                       test_ring, ring.objects))

    scores = {condition: {method: float(np.mean(values))
                          for method, values in methods.items()}
              for condition, methods in accum.items()}
    return GeneralizationResult(scores=scores, chance=chance, seeds=seeds)


def format_generalization(result: GeneralizationResult) -> str:
    lines = [
        "Generalization / transfer measurements "
        f"(mean over {result.seeds} seeds, synthetic families)",
        "Chance: " + ", ".join(
            f"{family}={value:.3f}"
            for family, value in sorted(result.chance.items())),
        "Zero-shot cross-domain transfer is not measured: no such "
        "mechanism exists (new domain = new entities, relations, "
        "output space). Ring condition is adaptation from scratch.",
        "",
    ]
    for condition, methods in result.scores.items():
        lines.append(condition)
        for method, value in methods.items():
            lines.append(f"  {method}: {value:.3f}")
    return "\n".join(lines)
