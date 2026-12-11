"""Ultra Cinematic Pipeline tests."""

import random

from fire_ocean.cinematic import (
    UltraCinematicPipeline, format_cinematic,
    run_cinematic_experiment)
from fire_ocean.generalization import make_group_shift_world
from fire_ocean.graph import Triple


def _labels(world):
    return {t.subject: int(t.obj[1:]) for t in world.type_triples}


def test_pipeline_stages_produce_state_and_generation():
    world = make_group_shift_world(0)
    pipe = UltraCinematicPipeline(labels=_labels(world))
    pipe.observe(list(world.type_triples))
    task = list(world.task)
    random.Random(7).shuffle(task)
    state = pipe.observe(task[:48])
    assert state.metrics.activated_entities > 0
    assert state.metrics.clusters_activated >= 3
    assert state.hypotheses
    assert all(h.inferred for h in state.hypotheses)
    assert state.causal_claim is False
    assert "step" in state.generate()


def test_activation_only_never_reaches_ultra():
    world = make_group_shift_world(0)
    pipe = UltraCinematicPipeline(
        labels=_labels(world), integration=False)
    pipe.observe(list(world.type_triples))
    for start in range(0, len(world.task), 24):
        state = pipe.observe(list(world.task[start:start + 24]))
        assert state.hypotheses == []
        assert state.metrics.is_ultra is False


def test_novelty_counts_new_hypotheses_only():
    world = make_group_shift_world(1)
    pipe = UltraCinematicPipeline(labels=_labels(world))
    pipe.observe(list(world.type_triples))
    task = list(world.task)
    random.Random(7).shuffle(task)
    first = pipe.observe(task[:48])
    second = pipe.observe(task[:48])
    assert first.metrics.hypotheses > 0
    assert second.metrics.hypotheses == 0
    assert second.metrics.is_ultra is False


def test_experiment_distinguishes_integration_from_activation():
    result = run_cinematic_experiment(seeds=3)
    assert result.ultra_steps > 0
    assert result.ultra_precision == 1.0
    assert result.activation_only_coverage == 0.0
    # Destroying cluster structure destroys hypothesis quality:
    # integration, not mere simultaneous activation, carries it.
    assert result.shuffled_precision < result.ultra_precision
    assert "Ultra Cinematic" in format_cinematic(result)


def test_ring_family_convergence_is_not_correctness():
    result = run_cinematic_experiment(seeds=3, family="ring")
    # Dense, coherent-looking convergence still occurs, but the
    # peer schema does not hold on a ring: precision stays at zero.
    assert result.ultra_steps > 0
    assert result.ultra_precision == 0.0


def test_derived_clusters_without_type_prior():
    pipe = UltraCinematicPipeline()
    batch = [Triple(f"e{i}", "r0", "g0") for i in range(6)]
    batch += [Triple(f"f{i}", "r0", "g1") for i in range(6)]
    state = pipe.observe(batch)
    assert state.metrics.clusters_total == 2
