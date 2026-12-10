"""Stage 3: one closed autonomous cycle (not AGI).

Stage 2 built the pieces separately -- zero-weight-update prediction
(trajectory matching + symbolic rearrangement), concept formation,
and curiosity-driven observation.  Stage 3 connects them into a
single loop that runs without a teacher choosing the curriculum:

    predict (zero-weight) -> score own uncertainty -> curiosity picks
    the most uncertain query -> environment reveals only that triple
    -> episode stored in substrate + graph -> periodically revise
    concepts -> concepts feed later predictions -> repeat

No readout weights are trained anywhere in the loop.  What changes
over time is the stored episode set, the symbolic graph, and the
concept assignment -- state trajectories and symbolic structure, not
weights.

The environment is a synthetic relational world (latent entity
groups, relation-shifted answers, no ``type`` triples given away).
Held-out test triples are never observable.  The group structure is
supplied by the experimenter; this is a controlled test of the loop,
not evidence of general intelligence.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .graph import RelationGraph, Triple
from .model import FireOcean
from .stage2 import kmeans

RELATIONS = ["r0", "r1", "r2", "r3"]
_OFFSETS = [0, 1, 3, 5]


class RelationalWorld:
    """Oracle environment: reveals a triple only when queried.

    ``n_entities`` entities in ``n_groups`` latent groups; the answer
    to (entity, relation_j) is the canonical object of the group
    shifted by a fixed offset.  No type triples are provided, so
    group structure must be inferred from observed answers alone.
    A held-out test set is split off first and can never be observed.
    """

    def __init__(self, seed: int = 0, n_entities: int = 80,
                 n_groups: int = 8, n_test: int = 80) -> None:
        if n_entities % n_groups:
            raise ValueError("n_entities must divide into n_groups")
        self.entities = [f"e{i}" for i in range(n_entities)]
        self.relations = list(RELATIONS)
        self.objects = [f"g{i}" for i in range(n_groups)]
        per_group = n_entities // n_groups
        self.groups = {s: i // per_group
                       for i, s in enumerate(self.entities)}
        task = [Triple(s, self.relations[j],
                       self.objects[(self.groups[s] + _OFFSETS[j])
                                    % n_groups])
                for s in self.entities for j in range(len(self.relations))]
        rng = np.random.default_rng(seed)
        idx = rng.permutation(len(task))
        self.test = [task[i] for i in idx[:n_test]]
        self._pool = {(t.subject, t.relation): t
                      for t in (task[i] for i in idx[n_test:])}
        self.revealed = 0

    def candidates(self) -> list[tuple[str, str]]:
        """Queries the agent may still choose to observe."""
        return list(self._pool)

    def reveal(self, subject: str, relation: str) -> Triple:
        """Reveal one triple; it leaves the pool permanently."""
        key = (subject, relation)
        if key not in self._pool:
            raise KeyError(f"query {key} is not observable "
                           "(already revealed or held out)")
        self.revealed += 1
        return self._pool.pop(key)


@dataclass
class Prediction:
    obj: str
    uncertainty: float
    distribution: dict[str, float]
    method: str


@dataclass
class StepLog:
    step: int
    subject: str
    relation: str
    predicted: str
    uncertainty: float
    correct: bool
    held_out_accuracy: float | None = None


@dataclass
class CycleResult:
    log: list[StepLog] = field(default_factory=list)
    curve: dict[int, float] = field(default_factory=dict)
    calibration: dict[str, float] = field(default_factory=dict)


class FireOceanAgent:
    """The closed loop: predict -> uncertainty -> curiosity -> observe
    -> store episode -> revise concepts -> predict again.

    ``strategy`` is "curiosity" (observe the most uncertain query) or
    "random".  ``predictor`` is "full" (trajectory matching +
    concept-mediated symbolic analogy) or "trajectory" (ablation:
    no concepts, no symbolic votes).
    """

    def __init__(self, entities, relations, objects,
                 strategy: str = "curiosity", predictor: str = "full",
                 concept_every: int = 16, n_concepts: int = 8,
                 seed: int = 0, n_per_block: int = 128,
                 top_k: int = 5, sim_power: float = 8.0,
                 symbolic_weight: float = 5.0,
                 concept_weight: float = 0.5,
                 novelty_weight: float = 0.5,
                 symbolic_absence_penalty: float = 0.5) -> None:
        if strategy not in ("curiosity", "random"):
            raise ValueError("strategy must be 'curiosity' or 'random'")
        if predictor not in ("full", "trajectory", "minimal"):
            raise ValueError(
                "predictor must be 'full', 'trajectory', or 'minimal'")
        self.entities = list(entities)
        self.relations = list(relations)
        self.objects = list(objects)
        self.strategy = strategy
        self.predictor = predictor
        self.concept_every = int(concept_every)
        self.n_concepts = int(n_concepts)
        self.seed = int(seed)
        # Structural parameters (Stage 4 evolves these; no weights).
        self.top_k = int(top_k)
        self.sim_power = float(sim_power)
        self.symbolic_weight = float(symbolic_weight)
        self.concept_weight = float(concept_weight)
        self.novelty_weight = float(novelty_weight)
        self.symbolic_absence_penalty = float(symbolic_absence_penalty)
        self.rng = np.random.default_rng(1000 + self.seed)
        self.model = FireOcean(n_per_block=n_per_block, seed=seed)
        self.episodes: list[Triple] = []
        self.concepts: dict[str, str] = {}
        self._feature_cache: dict = {}
        self._episode_matrix: dict = {}
        self._concept_votes: dict = {}
        self._symbolic_index = None
        self._state_version = 0

    # -- substrate features, cached by context -------------------------
    def _features(self, subject: str, relation: str,
                  exclude: Triple | None = None) -> np.ndarray:
        """Query features; identical graph contexts share one drive.

        The model's own cache keys on observation count, which changes
        every step of the loop; keying on the context vector itself
        keeps candidate scoring fast enough to score the whole pool
        at every step.
        """
        objs = [t.obj for t in self.model.graph.outgoing(subject)
                if exclude is None or t != exclude]
        key = (tuple(sorted(objs)) if objs else ("s:" + subject,),
               relation)
        cached = self._feature_cache.get(key)
        if cached is not None:
            return cached
        if objs:
            context = np.mean(
                [self.model.embedder.embed("o:" + o) for o in objs],
                axis=0)
        else:
            context = self.model.embedder.embed("s:" + subject)
        reservoir = self.model._query_reservoir
        reservoir.reset()
        r = self.model.embedder.embed("r:" + relation)
        features = None
        for step in range(12):
            features = reservoir.step(context if step % 2 == 0 else r)
        if len(self._feature_cache) > 20000:
            self._feature_cache.clear()
        self._feature_cache[key] = features
        return features

    def _episode_features(self, relation: str):
        """Normalized stored-episode states for one relation (matrix)."""
        cached = self._episode_matrix.get(relation)
        if cached is not None and cached[0] == self._state_version:
            return cached[1], cached[2]
        rows, objs = [], []
        for triple in self.episodes:
            if triple.relation != relation:
                continue
            f = self._features(triple.subject, triple.relation,
                               exclude=triple)
            rows.append(f / np.linalg.norm(f))
            objs.append(self.objects.index(triple.obj))
        matrix = np.array(rows) if rows else np.zeros((0, 1))
        obj_idx = np.array(objs, dtype=int)
        self._episode_matrix[relation] = (self._state_version,
                                          matrix, obj_idx)
        return matrix, obj_idx

    def _concept_vote_counts(self, concept: str, relation: str):
        key = (concept, relation)
        cached = self._concept_votes.get(key)
        if cached is not None and cached[0] == self._state_version:
            return cached[1]
        counts = np.zeros(len(self.objects))
        for triple in self.episodes:
            if (triple.relation == relation
                    and self.concepts.get(triple.subject) == concept):
                counts[self.objects.index(triple.obj)] += 1
        self._concept_votes[key] = (self._state_version, counts)
        return counts

    # -- zero-weight prediction + self-scored uncertainty --------------
    def predict(self, subject: str, relation: str) -> Prediction:
        query = self._features(subject, relation)
        query = query / np.linalg.norm(query)
        distributions = []  # (distribution, weight, method)
        max_sim = 0.0
        matrix, obj_idx = self._episode_features(relation)
        if len(obj_idx):
            sims = matrix @ query
            max_sim = float(sims.max())
            # Top-k trajectory matching (Stage 2 measured k=1 best;
            # voting over all episodes dilutes the signal).
            top = np.argsort(-sims)[:self.top_k]
            weights = np.maximum(sims[top], 0.0) ** self.sim_power
            if weights.sum() > 0:
                votes = np.zeros(len(self.objects))
                np.add.at(votes, obj_idx[top], weights)
                distributions.append(
                    (votes / votes.sum(), max_sim, "trajectory"))
        if self.predictor == "full":
            symbolic = self._symbolic_votes(subject, relation)
            if symbolic is not None:
                counts, strength = symbolic
                distributions.append(
                    (counts / counts.sum(), self.symbolic_weight * strength, "symbolic"))
        if self.predictor in ("full", "minimal") \
                and subject in self.concepts:
            counts = self._concept_vote_counts(
                self.concepts[subject], relation)
            if counts.sum() > 0:
                dist_c = counts / counts.sum()
                # Concept votes are the weakest source (clusters
                # formed from sparse context can be wrong); weight
                # by their own concentration, capped low.
                distributions.append(
                    (dist_c, self.concept_weight * float(dist_c.max()),
                     "concept"))
        if not distributions:
            uniform = {o: 1.0 / len(self.objects) for o in self.objects}
            return Prediction(self.objects[0], 1.5, uniform, "none")
        total_weight = sum(w for _, w, _ in distributions)
        dist = sum(d * w for d, w, _ in distributions) / total_weight
        methods = [m for _, _, m in distributions]
        best = int(np.argmax(dist))
        # Uncertainty: vote disagreement plus trajectory novelty.
        # Monotonic in both; used for curiosity and calibration.
        uncertainty = float(1.0 - dist[best]
                            + self.novelty_weight * (1.0 - max_sim))
        if self.predictor == "full" and "symbolic" not in methods:
            # Self-model term: measured in Stage 3, predictions with
            # no symbolic peer evidence are usually wrong even when
            # the trajectory vote looks confident, so the agent
            # distrusts them explicitly.
            uncertainty += self.symbolic_absence_penalty
        return Prediction(
            self.objects[best], uncertainty,
            {o: float(dist[i]) for i, o in enumerate(self.objects)},
            "+".join(methods))

    def _symbolic_votes(self, subject: str, relation: str):
        """Peer analogy over graph structure (zero weight updates).

        Peers are subjects sharing an observed (relation, object) pair
        with the query subject -- a two-hop rearrangement
        subject -r-> obj <-r- peer -relation-> answer.  Peers vote
        with their observed answers, weighted by how many pairs they
        share.  In a deterministic group world a shared answer implies
        a shared latent group, which makes this rule strong; the vote
        form keeps it soft for noisier worlds.  Returns
        (weighted counts, strength) or None.
        """
        if (self._symbolic_index is None
                or self._symbolic_index[0] != self._state_version):
            by_pair: dict = {}
            answers: dict = {}
            observed: dict = {}
            for triple in self.episodes:
                by_pair.setdefault((triple.relation, triple.obj),
                                   []).append(triple.subject)
                answers[(triple.subject, triple.relation)] = triple.obj
                observed.setdefault(triple.subject, set()).add(
                    (triple.relation, triple.obj))
            self._symbolic_index = (self._state_version, by_pair,
                                    answers, observed)
        _, by_pair, answers, observed = self._symbolic_index
        mine = observed.get(subject, set())
        if not mine:
            return None
        shared: dict[str, int] = {}
        for pair in mine:
            for peer in by_pair.get(pair, []):
                if peer != subject:
                    shared[peer] = shared.get(peer, 0) + 1
        counts = np.zeros(len(self.objects))
        for peer, weight in shared.items():
            obj = answers.get((peer, relation))
            if obj is not None:
                counts[self.objects.index(obj)] += weight
        if counts.sum() == 0:
            return None
        concentration = float(counts.max() / counts.sum())
        strength = concentration * min(1.0, counts.sum() / 3.0)
        return counts, strength

    # -- observe + concept revision -------------------------------------
    def observe(self, triple: Triple) -> None:
        """Store the episode in substrate and graph (no weight update)."""
        self.model.observe([triple])
        self.episodes.append(triple)
        self._state_version += 1

    def revise_concepts(self) -> dict[str, str]:
        """Re-cluster entity context states; replace concept nodes."""
        # Drop the previous round's inferred concept triples so stale
        # assignments do not accumulate in the graph or the context.
        graph = RelationGraph()
        for triple in self.model.graph.observations:
            if triple.relation != "member_of_concept":
                graph.add(triple)
        self.model.graph = graph
        states = np.array([
            np.mean([self._features(e, r) for r in self.relations],
                    axis=0)
            for e in self.entities])
        labels, _, _ = kmeans(states, self.n_concepts, seed=self.seed)
        self.concepts = {e: f"concept_{int(labels[i])}"
                         for i, e in enumerate(self.entities)}
        self.model.concepts = dict(self.concepts)
        for entity, concept in self.concepts.items():
            self.model.graph.add(Triple(entity, "member_of_concept",
                                        concept, inferred=True))
        self._state_version += 1
        return dict(self.concepts)

    # -- evaluation ------------------------------------------------------
    def held_out_accuracy(self, test) -> float:
        return float(np.mean([
            self.predict(t.subject, t.relation).obj == t.obj
            for t in test]))

    def calibration(self, test) -> dict[str, float]:
        """Does self-scored uncertainty predict errors on held-out data?"""
        rows = [(self.predict(t.subject, t.relation).uncertainty,
                 self.predict(t.subject, t.relation).obj == t.obj)
                for t in test]
        rows.sort(key=lambda row: row[0])
        half = len(rows) // 2
        low = [c for _, c in rows[:half]]
        high = [c for _, c in rows[half:]]
        return {
            "low_uncertainty_accuracy": float(np.mean(low)),
            "high_uncertainty_accuracy": float(np.mean(high)),
            "mean_uncertainty": float(np.mean([u for u, _ in rows])),
        }

    # -- the closed loop --------------------------------------------------
    def run(self, world: RelationalWorld, budget: int = 128,
            checkpoints=(16, 32, 64, 128)) -> CycleResult:
        result = CycleResult()
        for step in range(1, budget + 1):
            candidates = world.candidates()
            if not candidates:
                break
            if self.strategy == "curiosity":
                scored = [
                    (self.predict(s, r).uncertainty
                     + self.rng.normal(0, 1e-9), s, r)
                    for s, r in candidates]
                _, subject, relation = max(scored)
            else:
                subject, relation = candidates[
                    int(self.rng.integers(len(candidates)))]
            prediction = self.predict(subject, relation)
            triple = world.reveal(subject, relation)
            self.observe(triple)
            if (self.predictor in ("full", "minimal")
                    and step % self.concept_every == 0):
                self.revise_concepts()
            held_out = None
            if step in checkpoints:
                held_out = self.held_out_accuracy(world.test)
                result.curve[step] = held_out
            result.log.append(StepLog(
                step=step, subject=subject, relation=relation,
                predicted=prediction.obj,
                uncertainty=prediction.uncertainty,
                correct=prediction.obj == triple.obj,
                held_out_accuracy=held_out))
        result.calibration = self.calibration(world.test)
        return result


CONDITIONS = {
    "curiosity+full": ("curiosity", "full"),
    "random+full": ("random", "full"),
    "curiosity+trajectory": ("curiosity", "trajectory"),
}


def run_experiment(seeds=range(5), budget: int = 128,
                   checkpoints=(16, 32, 64, 128)) -> dict:
    """All conditions under identical worlds/budgets, per seed.

    Returns {condition: {"curve": {step: (mean, std)},
    "calibration": {key: (mean, std)}}}.
    """
    seeds = list(seeds)
    summary = {}
    for name, (strategy, predictor) in CONDITIONS.items():
        curves, calibrations = [], []
        for seed in seeds:
            world = RelationalWorld(seed=seed)
            agent = FireOceanAgent(world.entities, world.relations,
                                   world.objects, strategy=strategy,
                                   predictor=predictor, seed=seed)
            result = agent.run(world, budget=budget,
                               checkpoints=checkpoints)
            curves.append(result.curve)
            calibrations.append(result.calibration)
        summary[name] = {
            "curve": {step: (float(np.mean([c[step] for c in curves])),
                             float(np.std([c[step] for c in curves])))
                      for step in checkpoints},
            "calibration": {
                key: (float(np.mean([c[key] for c in calibrations])),
                      float(np.std([c[key] for c in calibrations])))
                for key in calibrations[0]},
        }
    return summary
