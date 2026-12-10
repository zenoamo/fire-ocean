"""Fire Ocean: RCS-style relation graph over an RCRC substrate.

Architecture (prototype, not AGI):

- Symbolic layer (from RCS): observed (subject, relation, object)
  triples in a RelationGraph; backward search returns candidate
  explanation paths with ``causal_claim=False``.
- Dynamical substrate (from RCRC): a reversible integer-lattice
  reservoir.  Observed triples are encoded as event vectors and driven
  through it as an episodic stream.  Because the dynamics plus entropy
  tape are exactly invertible given the inputs, the stream can be
  rewound bit-for-bit -- episodic recall by reversal, at a measured
  tape cost in bits/step.
- Readout: the only trained part.  A ridge readout on reservoir
  features predicts the object of a (subject, relation) query.  The
  graph then explains (or fails to explain) the prediction with
  observed paths.  Prediction and explanation are kept separate:
  a readout score is correlation, a graph path is structure, neither
  is a causal claim.
"""

from __future__ import annotations

import numpy as np

from .encoding import HashEmbedder
from .graph import Explanation, RelationGraph, Triple
from .reservoir import ReversibleChaosReservoir, RidgeReadout
from .stage2 import RLSReadout, kmeans, uncertainty_margin


class FireOcean:
    def __init__(self, n_per_block: int = 128, embed_dim: int = 32,
                 coupling: str | None = None, seed: int = 0,
                 readout_alpha: float = 0.1) -> None:
        self.n_per_block = int(n_per_block)
        self.embed_dim = int(embed_dim)
        self.seed = int(seed)
        self.coupling = coupling or (
            "sparse" if self.n_per_block > 512 else "dense")
        self.embedder = HashEmbedder(self.embed_dim)
        self.graph = RelationGraph()
        self.reservoir = self._new_reservoir()
        self.readout = RidgeReadout(alpha=readout_alpha)
        self._entities: list[str] = []
        self.online_readout: RLSReadout | None = None
        self.concepts: dict[str, str] = {}
        self._episodic_inputs: list[np.ndarray] = []
        self._query_reservoir = self._new_reservoir()
        self._feature_cache: dict = {}

    def _new_reservoir(self) -> ReversibleChaosReservoir:
        return ReversibleChaosReservoir(
            n_per_block=self.n_per_block, input_dim=self.embed_dim,
            coupling=self.coupling, seed=self.seed)

    # -- episodic stream ------------------------------------------------
    def observe(self, triples) -> np.ndarray:
        """Store triples symbolically and drive them through the substrate."""
        features = None
        for triple in triples:
            if not isinstance(triple, Triple):
                triple = Triple(*triple)
            self.graph.add(triple)
            vec = self.embedder.embed_triple(
                triple.subject, triple.relation, triple.obj)
            self._episodic_inputs.append(vec)
            features = self.reservoir.step(vec)
        return features

    @property
    def episodic_steps(self) -> int:
        return len(self._episodic_inputs)

    @property
    def tape_bits_per_step(self) -> float:
        if not self._episodic_inputs:
            return 0.0
        return self.reservoir.tape_bits / len(self._episodic_inputs)

    def rewind(self, steps: int | None = None) -> None:
        """Exactly reverse the last ``steps`` observed events.

        The symbolic graph is *not* rewound: reversal is a property of
        the dynamical substrate (episodic state), while observed facts
        remain observed.  That asymmetry is deliberate.
        """
        if steps is None:
            steps = len(self._episodic_inputs)
        if steps > len(self._episodic_inputs):
            raise ValueError("cannot rewind past the start of the stream")
        inputs = self._episodic_inputs[len(self._episodic_inputs) - steps:]
        self.reservoir.reverse_run(np.array(inputs))
        del self._episodic_inputs[len(self._episodic_inputs) - steps:]

    # -- readout ---------------------------------------------------------
    def _context_vector(self, subject: str,
                          exclude: Triple | None = None) -> np.ndarray:
        """Mean embedding of the subject's observed objects in the graph.

        This is where the symbolic layer feeds the substrate: what is
        known about a subject (e.g. its type) becomes the query context.
        ``exclude`` removes one triple to avoid label leakage in training.
        Falls back to the subject embedding when nothing is observed.
        """
        vecs = [self.embedder.embed("o:" + t.obj)
                for t in self.graph.outgoing(subject)
                if exclude is None or t != exclude]
        if not vecs:
            return self.embedder.embed("s:" + subject)
        return np.mean(vecs, axis=0)

    def _query_features(self, subject: str, relation: str,
                        exclude: Triple | None = None) -> np.ndarray:
        """Reservoir features for a query, from a fresh substrate state.

        Graph context and relation embeddings alternate for 12 steps so
        the nonlinear dynamics can mix them; shorter drives measured
        much worse on held-out relational data (see README).
        """
        # Features depend only on graph context + relation; cache them
        # (keyed by observation count so graph changes invalidate).
        key = (subject, relation, exclude, len(self.graph.observations))
        cached = self._feature_cache.get(key)
        if cached is not None:
            return cached
        reservoir = self._query_reservoir
        reservoir.reset()
        context = self._context_vector(subject, exclude=exclude)
        r = self.embedder.embed("r:" + relation)
        features = None
        for step in range(12):
            features = reservoir.step(context if step % 2 == 0 else r)
        if len(self._feature_cache) > 10000:
            self._feature_cache.clear()
        self._feature_cache[key] = features
        return features

    def train_readout(self, triples, entities=None) -> None:
        triples = [t if isinstance(t, Triple) else Triple(*t)
                   for t in triples]
        if entities is None:
            entities = sorted({t.obj for t in triples}
                              | {t.subject for t in triples})
        self._entities = list(entities)
        index = {e: i for i, e in enumerate(self._entities)}
        X = np.array([self._query_features(t.subject, t.relation,
                                           exclude=t)
                      for t in triples])
        Y = np.zeros((len(triples), len(self._entities)))
        for i, t in enumerate(triples):
            Y[i, index[t.obj]] = 1.0
        self.readout.fit(X, Y)

    def predict(self, subject: str, relation: str):
        """Predict an object; return (entity, scores, explanation)."""
        if not self._entities:
            raise ValueError("readout is not trained")
        scores = self.readout.predict(
            self._query_features(subject, relation)[None, :])[0]
        best = self._entities[int(np.argmax(scores))]
        explanation = self.graph.explain_prediction(subject, relation, best)
        return best, scores, explanation

    # -- Stage 2: online learning, concepts, curiosity ------------------
    def enable_online(self, entities, forgetting: float = 1.0,
                      alpha: float = 0.1) -> None:
        """Start an RLS readout that learns triple-by-triple (Stage 2)."""
        self._entities = list(entities)
        self.online_readout = RLSReadout(
            n_features=2 * self.n_per_block,
            n_outputs=len(self._entities),
            alpha=alpha, forgetting=forgetting)

    def _online_scores(self, subject: str, relation: str,
                       exclude: Triple | None = None) -> np.ndarray:
        if self.online_readout is None:
            raise ValueError("online readout not enabled")
        features = self._query_features(subject, relation, exclude=exclude)
        return self.online_readout.predict(features[None, :])[0]

    def predict_online(self, subject: str, relation: str):
        """Predict with the online readout; return (entity, scores)."""
        scores = self._online_scores(subject, relation)
        return self._entities[int(np.argmax(scores))], scores

    def learn_online(self, triple) -> bool:
        """Predict-then-update on one triple; return whether it was right.

        The triple is used as a supervised example only; it is not added
        to the symbolic graph (use ``observe`` for that), so graph
        context cannot leak the answer.
        """
        if not isinstance(triple, Triple):
            triple = Triple(*triple)
        if self.online_readout is None:
            raise ValueError("online readout not enabled")
        features = self._query_features(
            triple.subject, triple.relation, exclude=triple)
        scores = self.online_readout.predict(features[None, :])[0]
        correct = self._entities[int(np.argmax(scores))] == triple.obj
        self.online_readout.update(
            features, self._entities.index(triple.obj))
        return correct

    def online_accuracy(self, triples) -> float:
        triples = [t if isinstance(t, Triple) else Triple(*t)
                   for t in triples]
        correct = sum(
            self.predict_online(t.subject, t.relation)[0] == t.obj
            for t in triples)
        return correct / len(triples)

    def uncertainty(self, subject: str, relation: str) -> float:
        """Curiosity score for a candidate query (higher = less sure)."""
        scores = self._online_scores(subject, relation)
        return float(uncertainty_margin(scores[None, :])[0])

    def entity_state(self, entity: str, relations) -> np.ndarray:
        """Mean reservoir context state of an entity over relations."""
        return np.mean([self._query_features(entity, r)
                        for r in relations], axis=0)

    def form_concepts(self, entities, relations, k: int,
                      seed: int = 0) -> dict[str, str]:
        """Cluster entity context states into unnamed concept nodes.

        Concepts are inserted into the graph as inferred
        ``member_of_concept`` triples, so they stay out of observed-only
        backward search.  Returns {entity: concept_name}.
        """
        entities = list(entities)
        states = np.array([self.entity_state(e, relations)
                           for e in entities])
        labels, _, _ = kmeans(states, k, seed=seed)
        self.concepts = {e: f"concept_{int(labels[i])}"
                         for i, e in enumerate(entities)}
        for entity, concept in self.concepts.items():
            self.graph.add(Triple(entity, "member_of_concept", concept,
                                  inferred=True))
        return dict(self.concepts)

    # -- Stage 2b: learning without weight updates ----------------------
    def predict_trajectory(self, subject: str, relation: str, episodes,
                           k: int = 1):
        """Zero-weight-update prediction by trajectory matching.

        No readout is trained.  The query's reservoir context state is
        compared (cosine) with stored episode states for the same
        relation, and the nearest neighbors' observed objects vote.
        Memory lives in the stored episodes and the dynamics, not in
        updated weights.
        """
        query = self._query_features(subject, relation)
        query = query / np.linalg.norm(query)
        sims = []
        for triple in episodes:
            if not isinstance(triple, Triple):
                triple = Triple(*triple)
            if triple.relation != relation:
                continue
            features = self._query_features(
                triple.subject, triple.relation, exclude=triple)
            sim = float(query @ (features / np.linalg.norm(features)))
            sims.append((sim, triple.obj))
        if not sims:
            raise ValueError("no stored episodes for this relation")
        sims.sort(key=lambda item: item[0], reverse=True)
        votes: dict[str, float] = {}
        for sim, obj in sims[:k]:
            votes[obj] = votes.get(obj, 0.0) + max(sim, 0.0) ** 4
        best = max(votes, key=votes.get)
        return best, sims[:k]

    def predict_symbolic(self, subject: str, relation: str,
                         peer_relation: str = "type"):
        """Zero-weight-update prediction by symbolic rearrangement.

        Peers are subjects sharing a ``peer_relation`` object with the
        query subject; their observed ``relation`` objects vote.  This
        is analogy over graph structure, with a hand-designed rule --
        no weights anywhere.  Returns (object or None, votes).
        """
        mine = {t.obj for t in self.graph.outgoing(subject)
                if t.relation == peer_relation and not t.inferred}
        votes: dict[str, int] = {}
        if mine:
            peers = {t.subject for t in self.graph.observations
                     if t.relation == peer_relation and t.obj in mine
                     and t.subject != subject and not t.inferred}
            for triple in self.graph.observations:
                if (triple.subject in peers
                        and triple.relation == relation
                        and not triple.inferred):
                    votes[triple.obj] = votes.get(triple.obj, 0) + 1
        if not votes:
            return None, votes
        return max(votes, key=votes.get), votes

    def predict_zero_weight(self, subject: str, relation: str, episodes):
        """Symbolic analogy if it has votes, else trajectory matching."""
        symbolic, votes = self.predict_symbolic(subject, relation)
        if symbolic is not None:
            return symbolic, "symbolic", votes
        trajectory, neighbors = self.predict_trajectory(
            subject, relation, episodes)
        return trajectory, "trajectory", neighbors

    def accuracy(self, triples) -> float:
        triples = [t if isinstance(t, Triple) else Triple(*t)
                   for t in triples]
        correct = sum(self.predict(t.subject, t.relation)[0] == t.obj
                      for t in triples)
        return correct / len(triples)
