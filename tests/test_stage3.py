import numpy as np
import pytest

from fire_ocean.cycle import FireOceanAgent, RelationalWorld


def _agent(world, **kw):
    return FireOceanAgent(world.entities, world.relations,
                          world.objects, **kw)


def test_world_never_reveals_held_out_or_twice():
    world = RelationalWorld(seed=0)
    held_out = {(t.subject, t.relation) for t in world.test}
    assert not held_out & set(world.candidates())
    subject, relation = world.candidates()[0]
    world.reveal(subject, relation)
    with pytest.raises(KeyError):
        world.reveal(subject, relation)
    with pytest.raises(KeyError):
        world.reveal(*next(iter(held_out)))


def test_cycle_logs_every_step_and_curve():
    world = RelationalWorld(seed=0)
    agent = _agent(world, seed=0)
    result = agent.run(world, budget=32, checkpoints=(16, 32))
    assert len(result.log) == 32
    assert set(result.curve) == {16, 32}
    assert world.revealed == 32
    assert len(agent.episodes) == 32
    assert all(0.0 <= entry.uncertainty for entry in result.log)


def test_no_readout_weights_are_trained_in_loop():
    world = RelationalWorld(seed=0)
    agent = _agent(world, seed=0)
    agent.run(world, budget=32, checkpoints=(32,))
    # The ridge/RLS readouts exist on the model but the cycle never
    # trains them: learning is episodes + graph + concepts only.
    assert agent.model.online_readout is None
    assert not hasattr(agent.model.readout, "w") or \
        agent.model.readout.w is None or \
        not np.any(agent.model.readout.w)


def test_concepts_are_revised_not_accumulated():
    world = RelationalWorld(seed=0)
    agent = _agent(world, seed=0, concept_every=8)
    agent.run(world, budget=24, checkpoints=(24,))
    concept_triples = [t for t in agent.model.graph.observations
                       if t.relation == "member_of_concept"]
    assert len(concept_triples) == len(world.entities)
    assert all(t.inferred for t in concept_triples)
    assert set(agent.concepts) == set(world.entities)


def test_curiosity_full_beats_trajectory_ablation():
    # Measured over 5 seeds at budget 128: 0.972 vs 0.490.  A smaller
    # 2-seed check keeps the suite fast while guarding the ordering.
    accuracies = {}
    for predictor in ("full", "trajectory"):
        values = []
        for seed in range(2):
            world = RelationalWorld(seed=seed)
            agent = _agent(world, seed=seed, predictor=predictor)
            result = agent.run(world, budget=128, checkpoints=(128,))
            values.append(result.curve[128])
        accuracies[predictor] = float(np.mean(values))
    assert accuracies["full"] > accuracies["trajectory"] + 0.2


def test_uncertainty_predicts_errors_for_full_agent():
    # Measured over 5 seeds: low-uncertainty half 1.000 accurate,
    # high-uncertainty half 0.945.  Check the ordering on 2 seeds.
    lows, highs = [], []
    for seed in range(2):
        world = RelationalWorld(seed=seed)
        agent = _agent(world, seed=seed)
        result = agent.run(world, budget=128, checkpoints=(128,))
        lows.append(result.calibration["low_uncertainty_accuracy"])
        highs.append(result.calibration["high_uncertainty_accuracy"])
    assert np.mean(lows) >= np.mean(highs)
