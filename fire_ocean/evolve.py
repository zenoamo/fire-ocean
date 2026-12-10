"""Stage 4: self-evolution of structure/parameters (not AGI).

The agent evolves its own structural parameters -- concept count and
revision cadence, trajectory-matching sharpness, source weights,
curiosity/self-model coefficients -- by mutation and selection on a
*validation* stream.  Guardrails, enforced in code:

- Evolution operates on structure/parameters only.  No pretraining,
  no readout weight training, no substrate weight changes.
- Selection uses validation worlds (seeds disjoint from the final
  held-out evaluation seeds, checked in ``evolve``); the held-out
  test worlds are never used for selection.
- Every evaluated variant is logged with its config, validation
  score, and whether it survived -- the mutation log is auditable,
  and reverting is just re-selecting an earlier logged config.

Whether evolution actually helps beyond the hand-set defaults is
measured, not assumed; see the README for the numbers, including
the possibility that it overfits validation or does nothing.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .cycle import FireOceanAgent, RelationalWorld

# Discrete mutation choices per structural parameter.
CHOICES = {
    "top_k": [1, 3, 5, 9],
    "sim_power": [2.0, 4.0, 8.0, 16.0],
    "symbolic_weight": [1.0, 3.0, 5.0, 10.0],
    "concept_weight": [0.0, 0.25, 0.5, 1.0],
    "novelty_weight": [0.0, 0.25, 0.5, 1.0],
    "symbolic_absence_penalty": [0.0, 0.25, 0.5, 1.0],
    "concept_every": [8, 16, 32],
    "n_concepts": [4, 8, 12, 16],
}


@dataclass(frozen=True)
class AgentConfig:
    """Structural parameters of the cycle agent (no weights)."""

    top_k: int = 5
    sim_power: float = 8.0
    symbolic_weight: float = 5.0
    concept_weight: float = 0.5
    novelty_weight: float = 0.5
    symbolic_absence_penalty: float = 0.5
    concept_every: int = 16
    n_concepts: int = 8

    def mutate(self, rng: np.random.Generator) -> "AgentConfig":
        """Change 1-2 parameters to neighbouring discrete choices."""
        values = asdict(self)
        fields = list(CHOICES)
        for name in rng.choice(fields, size=int(rng.integers(1, 3)),
                               replace=False):
            choices = CHOICES[name]
            index = choices.index(values[name])
            step = int(rng.choice([-1, 1]))
            index = min(max(index + step, 0), len(choices) - 1)
            values[name] = choices[index]
        return AgentConfig(**values)


@dataclass
class MutationRecord:
    generation: int
    config: AgentConfig
    validation_score: float
    survived: bool = False


@dataclass
class EvolutionResult:
    best_config: AgentConfig
    best_validation_score: float
    default_validation_score: float
    log: list[MutationRecord] = field(default_factory=list)


def evaluate_config(config: AgentConfig, seeds, budget: int = 64,
                    predictor: str = "full") -> float:
    """Mean held-out accuracy at ``budget`` on the given worlds.

    Used with validation seeds for selection and, separately, with
    disjoint test seeds for the final comparison.
    """
    scores = []
    for seed in seeds:
        world = RelationalWorld(seed=seed)
        agent = FireOceanAgent(world.entities, world.relations,
                               world.objects, seed=seed,
                               predictor=predictor, **asdict(config))
        result = agent.run(world, budget=budget,
                           checkpoints=(budget,))
        scores.append(result.curve[budget])
    return float(np.mean(scores))


def evolve(validation_seeds=(100, 101), test_seeds=range(5),
           generations: int = 3, population: int = 5,
           budget: int = 64, seed: int = 0,
           predictor: str = "full") -> EvolutionResult:
    """Mutate/select structural parameters on validation worlds only.

    ``test_seeds`` are accepted only to enforce disjointness from
    ``validation_seeds``; they are never evaluated here.
    """
    validation_seeds = list(validation_seeds)
    if set(validation_seeds) & set(test_seeds):
        raise ValueError("validation and test seeds must be disjoint: "
                         "held-out worlds are never used for selection")
    rng = np.random.default_rng(seed)
    default = AgentConfig()
    log: list[MutationRecord] = []
    current = [default] + [default.mutate(rng)
                           for _ in range(population - 1)]
    default_score = None
    best_config, best_score = default, -1.0
    for generation in range(generations):
        records = []
        for config in current:
            score = evaluate_config(config, validation_seeds,
                                    budget=budget, predictor=predictor)
            record = MutationRecord(generation, config, score)
            records.append(record)
            log.append(record)
            if config == default and default_score is None:
                default_score = score
        records.sort(key=lambda r: r.validation_score, reverse=True)
        survivors = records[:max(2, population // 2)]
        for record in survivors:
            record.survived = True
        if records[0].validation_score > best_score:
            best_config = records[0].config
            best_score = records[0].validation_score
        current = [r.config for r in survivors]
        while len(current) < population:
            parent = survivors[int(rng.integers(len(survivors)))].config
            current.append(parent.mutate(rng))
    return EvolutionResult(best_config=best_config,
                           best_validation_score=best_score,
                           default_validation_score=default_score,
                           log=log)
