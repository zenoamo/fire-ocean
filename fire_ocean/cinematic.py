"""Ultra Cinematic Pipeline: an operationalisation, not a claim.

User definition (2026-12-12): *Ultra Cinematic* is a phenomenon in
which multiple pieces of knowledge, concepts and hypotheses inside an
AI integrate in a single moment, producing an abnormally dense
semantic representation.

Pipeline::

    Input / Observation
      -> Relational Activation   (RCS-style relation spreading)
      -> Cinematic Convergence   (hypothesised core phenomenon:
                                  concepts / causal candidates /
                                  predictions integrate)
      -> Ultra Cinematic State   (dense, coherent representation)
      -> Generation / Prediction

This module makes each stage measurable so the name does not run
ahead of the evidence.  In particular it separates

* **simultaneous activation** -- many distant clusters light up in
  the same step, from
* **integration** -- that activation actually produces new
  hypotheses (peer-analogy inferred triples) connecting what was
  activated.

A step is labelled an Ultra Cinematic State only when predeclared
thresholds on simultaneity, integration, density and coherence are
all met (see ``ULTRA_*`` constants).  Whether such steps predict
better than other steps -- and better than matched controls with
integration disabled or cluster labels shuffled -- is measured by
``run_cinematic_experiment``.  Nothing here claims the phenomenon
exists beyond this operational definition; ``causal_claim`` is
False throughout, as everywhere in Fire Ocean.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field

from .autonomy import peer_predict
from .generalization import make_group_shift_world, make_ring_world
from .graph import RelationGraph, Triple

# Predeclared Ultra Cinematic State thresholds.  Chosen from the
# definition (multiple distant clusters, real integration, dense,
# coherent) before running the experiment; not tuned to outcomes.
ULTRA_MIN_CLUSTERS = 3
ULTRA_MIN_HYPOTHESES = 5
ULTRA_MIN_COHERENCE = 0.8
ULTRA_MIN_SCORE = 0.5
# Density normalisation: 5 meaning units (activated triples +
# hypotheses) per input triple counts as fully dense.
DENSITY_FULL = 5.0


@dataclass(frozen=True)
class CinematicMetrics:
    """One step's convergence measurements (all in [0, 1] except
    counts and raw density)."""

    activated_entities: int
    activated_triples: int
    clusters_activated: int
    clusters_total: int
    simultaneity: float      # cluster spread x activation entropy
    hypotheses: int
    integration: float       # hypotheses per activated entity, capped
    density: float           # meaning units per input triple (raw)
    coherence: float         # mean peer-vote share of hypotheses
    convergence_score: float  # geometric mean of the four components
    is_ultra: bool


@dataclass
class CinematicState:
    """Output of one pipeline step (the would-be Ultra state)."""

    step: int
    metrics: CinematicMetrics
    hypotheses: list[Triple] = field(default_factory=list)
    predictions: list[tuple[str, str, str, float]] = field(
        default_factory=list)
    causal_claim: bool = False

    def generate(self) -> str:
        """Generation stage: a compact textual rendering."""
        m = self.metrics
        label = "ULTRA CINEMATIC" if m.is_ultra else "ordinary"
        lines = [
            f"[{label}] step {self.step}: "
            f"{m.activated_entities} entities / "
            f"{m.clusters_activated} clusters activated, "
            f"{m.hypotheses} hypotheses, density {m.density:.2f}, "
            f"coherence {m.coherence:.2f}, "
            f"convergence {m.convergence_score:.3f}",
        ]
        for subject, relation, obj, conf in self.predictions[:5]:
            lines.append(
                f"  predict {subject} -{relation}-> {obj} "
                f"({conf:.2f})")
        return "\n".join(lines)


class UltraCinematicPipeline:
    """Five-stage pipeline over a :class:`RelationGraph`.

    ``labels`` optionally supplies entity clusters; without it,
    clusters are derived from identical relation profiles
    (signature classes), so no group prior is smuggled in.
    ``integration=False`` is the activation-only control: relations
    spread exactly the same way, but no hypotheses are formed, so
    simultaneous activation alone can never reach the Ultra state.
    """

    def __init__(self, labels: dict[str, int] | None = None,
                 integration: bool = True, depth: int = 2) -> None:
        self.graph = RelationGraph()
        self.labels = labels
        self.integration = integration
        self.depth = depth
        self._observed: list[Triple] = []
        self._step = 0
        # Novelty tracking: Ultra Cinematic is a *moment*, so
        # integration/density count what is newly produced this
        # step, not the cumulative graph (which saturates).
        self._prev_hypotheses: set[tuple[str, str, str]] = set()
        self._prev_touched: set[tuple[str, str, str]] = set()

    # -- stage 2: relational activation --------------------------------
    def _activate(self, seeds: set[str]) -> tuple[set[str], set]:
        adjacency: dict[str, set[str]] = defaultdict(set)
        for t in self._observed:
            if t.relation == "type":
                continue  # declared prior label, not an activation edge
            adjacency[t.subject].add(t.obj)
            adjacency[t.obj].add(t.subject)
        activated = set(seeds)
        frontier = deque((s, 0) for s in seeds)
        seen_depth = {s: 0 for s in seeds}
        while frontier:
            node, d = frontier.popleft()
            if d >= self.depth:
                continue
            for nxt in adjacency.get(node, ()):
                if nxt not in seen_depth:
                    seen_depth[nxt] = d + 1
                    activated.add(nxt)
                    frontier.append((nxt, d + 1))
        touched = {(t.subject, t.relation, t.obj)
                   for t in self._observed
                   if t.relation != "type"
                   and (t.subject in activated
                        or t.obj in activated)}
        return activated, touched

    def _clusters(self) -> dict[str, int]:
        if self.labels is not None:
            return dict(self.labels)
        profiles: dict[str, tuple] = {}
        by_subject: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for t in self._observed:
            if t.relation != "type":
                by_subject[t.subject].append((t.relation, t.obj))
        for subject, pairs in by_subject.items():
            profiles[subject] = tuple(sorted(pairs))
        classes: dict[tuple, int] = {}
        labels: dict[str, int] = {}
        for subject, profile in profiles.items():
            if profile not in classes:
                classes[profile] = len(classes)
            labels[subject] = classes[profile]
        return labels

    # -- stages 1-5 -----------------------------------------------------
    def observe(self, batch: list[Triple]) -> CinematicState:
        """Run one full pipeline step over an observation batch."""
        self._step += 1
        # Stage 1: input / observation.
        for triple in batch:
            self.graph.add(triple)
            if not triple.inferred:
                self._observed.append(triple)
        seeds = {t.subject for t in batch} | {t.obj for t in batch}

        # Stage 2: relational activation.
        activated, touched_keys = self._activate(seeds)
        touched = len(touched_keys - self._prev_touched)
        self._prev_touched |= touched_keys
        labels = self._clusters()
        cluster_counts = Counter(
            labels[e] for e in activated if e in labels)
        clusters_total = len(set(labels.values())) or 1
        spread = len(cluster_counts) / clusters_total
        total = sum(cluster_counts.values())
        if total and len(cluster_counts) > 1:
            entropy = -sum(
                (c / total) * math.log(c / total)
                for c in cluster_counts.values())
            entropy /= math.log(len(cluster_counts))
        else:
            entropy = 0.0
        simultaneity = spread * entropy

        # Stage 3: cinematic convergence (integration proper).
        hypotheses: list[Triple] = []
        predictions: list[tuple[str, str, str, float]] = []
        if self.integration:
            known = {(t.subject, t.relation) for t in self._observed}
            relations = sorted({t.relation for t in self._observed
                                if t.relation != "type"})
            for subject in sorted(activated):
                if subject not in labels:
                    continue
                for relation in relations:
                    if (subject, relation) in known:
                        continue
                    obj, conf = peer_predict(
                        self._observed, labels, subject, relation)
                    if obj is not None:
                        hypotheses.append(Triple(
                            subject, relation, obj,
                            inferred=True, confidence=conf))
                        predictions.append(
                            (subject, relation, obj, conf))
        fresh = [h for h in hypotheses
                 if (h.subject, h.relation, h.obj)
                 not in self._prev_hypotheses]
        self._prev_hypotheses |= {
            (h.subject, h.relation, h.obj) for h in hypotheses}
        hypotheses = fresh
        predictions = [(h.subject, h.relation, h.obj, h.confidence)
                       for h in fresh]
        integration = min(
            1.0, len(hypotheses) / max(1, len(activated)))
        coherence = (
            sum(h.confidence for h in hypotheses) / len(hypotheses)
            if hypotheses else 0.0)
        density = (touched + len(hypotheses)) / max(1, len(batch))
        components = [simultaneity, integration, coherence,
                      min(1.0, density / DENSITY_FULL)]
        score = math.exp(
            sum(math.log(max(c, 1e-9)) for c in components)
            / len(components)) if all(c > 0 for c in components) else 0.0
        is_ultra = (
            len(cluster_counts) >= ULTRA_MIN_CLUSTERS
            and len(hypotheses) >= ULTRA_MIN_HYPOTHESES
            and coherence >= ULTRA_MIN_COHERENCE
            and score >= ULTRA_MIN_SCORE)
        metrics = CinematicMetrics(
            activated_entities=len(activated),
            activated_triples=touched,
            clusters_activated=len(cluster_counts),
            clusters_total=clusters_total,
            simultaneity=simultaneity,
            hypotheses=len(hypotheses),
            integration=integration,
            density=density,
            coherence=coherence,
            convergence_score=score,
            is_ultra=is_ultra)
        # Stages 4-5: state + generation live on CinematicState.
        return CinematicState(
            step=self._step, metrics=metrics,
            hypotheses=hypotheses, predictions=predictions)


@dataclass
class CinematicExperiment:
    steps: int
    ultra_steps: int
    ultra_precision: float
    ultra_coverage: float
    ordinary_precision: float
    ordinary_coverage: float
    activation_only_precision: float
    activation_only_coverage: float
    shuffled_precision: float
    shuffled_coverage: float
    mean_score_ultra: float
    mean_score_ordinary: float


def run_cinematic_experiment(seeds: int = 5, batch_size: int = 12,
                             family: str = "group_shift",
                             ) -> CinematicExperiment:
    """Stream group-shift observations; score each step's hypotheses
    against the still-unobserved truth of that seed's world.

    Matched controls at every step: (a) activation-only -- same
    spreading, integration disabled; (b) shuffled cluster labels --
    same integration machinery, destroyed cluster structure.
    ``type`` triples are observed first as declared prior structure
    (they reveal the groups; that prior is *not* hidden).
    Coverage denominators are the unobserved queries available at
    the steps in each bucket, so ultra/ordinary are comparable.
    """
    # bucket -> [correct, made, queries, score_sum, steps]
    buckets = {name: [0, 0, 0, 0.0, 0]
               for name in ("ultra", "ordinary", "control",
                            "shuffled")}
    steps = 0
    for seed in range(seeds):
        world = (make_group_shift_world(seed)
                 if family == "group_shift"
                 else make_ring_world(seed))
        rng = random.Random(1000 + seed)
        task = list(world.task)
        rng.shuffle(task)
        truth = {(t.subject, t.relation): t.obj for t in task}
        labels = {}
        for t in world.type_triples:
            digits = "".join(c for c in t.obj if c.isdigit())
            labels[t.subject] = int(digits) if digits else 0
        values = list(labels.values())
        rng.shuffle(values)
        shuffled_labels = dict(zip(labels, values))
        pipes = {
            "main": UltraCinematicPipeline(labels=labels),
            "control": UltraCinematicPipeline(
                labels=labels, integration=False),
            "shuffled": UltraCinematicPipeline(
                labels=shuffled_labels),
        }
        for pipe in pipes.values():
            pipe.observe(list(world.type_triples))
        observed_keys: set[tuple[str, str]] = set()
        for start in range(0, len(task), batch_size):
            batch = task[start:start + batch_size]
            observed_keys |= {(t.subject, t.relation) for t in batch}
            remaining = {k: v for k, v in truth.items()
                         if k not in observed_keys}
            steps += 1
            states = {name: pipe.observe(batch)
                      for name, pipe in pipes.items()}
            named = [
                ("ultra" if states["main"].metrics.is_ultra
                 else "ordinary", states["main"]),
                ("control", states["control"]),
                ("shuffled", states["shuffled"]),
            ]
            for name, state in named:
                bucket = buckets[name]
                bucket[2] += len(remaining)
                bucket[3] += state.metrics.convergence_score
                bucket[4] += 1
                for subject, relation, obj, _ in state.predictions:
                    if (subject, relation) in remaining:
                        bucket[1] += 1
                        bucket[0] += (
                            remaining[(subject, relation)] == obj)

    def pc(name: str) -> tuple[float, float]:
        correct, made, queries, _, _ = buckets[name]
        return (correct / made if made else 0.0,
                made / queries if queries else 0.0)

    up, uc = pc("ultra")
    op, oc = pc("ordinary")
    cp, cc = pc("control")
    sp, sc = pc("shuffled")
    return CinematicExperiment(
        steps=steps, ultra_steps=buckets["ultra"][4],
        ultra_precision=up, ultra_coverage=uc,
        ordinary_precision=op, ordinary_coverage=oc,
        activation_only_precision=cp, activation_only_coverage=cc,
        shuffled_precision=sp, shuffled_coverage=sc,
        mean_score_ultra=(
            buckets["ultra"][3] / buckets["ultra"][4]
            if buckets["ultra"][4] else 0.0),
        mean_score_ordinary=(
            buckets["ordinary"][3] / buckets["ordinary"][4]
            if buckets["ordinary"][4] else 0.0))


def format_cinematic(result: CinematicExperiment) -> str:
    return "\n".join([
        "Ultra Cinematic Pipeline experiment "
        "(synthetic world, type prior declared)",
        f"  steps {result.steps}, ultra steps {result.ultra_steps}",
        f"  ultra    precision {result.ultra_precision:.3f} "
        f"coverage {result.ultra_coverage:.3f} "
        f"mean convergence {result.mean_score_ultra:.3f}",
        f"  ordinary precision {result.ordinary_precision:.3f} "
        f"coverage {result.ordinary_coverage:.3f} "
        f"mean convergence {result.mean_score_ordinary:.3f}",
        f"  activation-only (no integration) precision "
        f"{result.activation_only_precision:.3f} coverage "
        f"{result.activation_only_coverage:.3f}",
        f"  shuffled clusters precision "
        f"{result.shuffled_precision:.3f} coverage "
        f"{result.shuffled_coverage:.3f}",
    ])
