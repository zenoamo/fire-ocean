"""Core substrate and stages 2-6: reservoir, readout, autonomous cycle, evolution, dialogue, minimal prior.

Consolidated 2026-12-11 from: test_fire_ocean.py, test_stage2.py, test_stage3.py, test_stage4.py, test_stage5.py, test_stage6.py.
Test bodies are unchanged; section banners mark the original files.
"""


# --- formerly test_fire_ocean.py ---

import numpy as np
import pytest

from fire_ocean import FireOcean, RelationGraph, Triple
from fire_ocean.dataset import OBJECTS, make_dataset
from fire_ocean.reservoir import ReversibleChaosReservoir


def test_sparse_reservoir_reverses_exactly():
    reservoir = ReversibleChaosReservoir(
        n_per_block=512, input_dim=8, coupling="sparse", seed=1)
    inputs = np.random.default_rng(0).normal(size=(100, 8))
    reservoir.run(inputs)
    assert reservoir.tape_bits > 0
    reservoir.reverse_run(inputs)
    assert not reservoir.a.any() and not reservoir.b.any()
    assert reservoir.tape_bits == 0


def test_dense_reservoir_still_reverses_exactly():
    reservoir = ReversibleChaosReservoir(
        n_per_block=64, input_dim=4, coupling="dense", seed=2)
    inputs = np.random.default_rng(1).normal(size=(100, 4))
    reservoir.run(inputs)
    reservoir.reverse_run(inputs)
    assert not reservoir.a.any() and not reservoir.b.any()
    assert reservoir.tape_bits == 0


def test_episodic_rewind_restores_state_but_keeps_graph():
    model = FireOcean(n_per_block=64)
    triples = [Triple("a", "knows", "b"), Triple("b", "knows", "c"),
               Triple("c", "type", "g0")]
    model.observe(triples)
    assert model.episodic_steps == 3
    model.rewind(2)
    assert model.episodic_steps == 1
    model.rewind()
    assert not model.reservoir.a.any() and not model.reservoir.b.any()
    assert model.reservoir.tape_bits == 0
    # Symbolic facts remain observed; only substrate state rewound.
    assert len(model.graph) == 3
    with pytest.raises(ValueError):
        model.rewind(1)


def test_backward_search_paths_and_no_causal_claim():
    graph = RelationGraph()
    graph.add_triple("a", "leads_to", "b")
    graph.add_triple("b", "leads_to", "c")
    graph.add_triple("x", "leads_to", "c")
    graph.add_triple("y", "leads_to", "c", inferred=True)
    explanation = graph.backward_paths("c", max_depth=2)
    assert explanation.causal_claim is False
    starts = {p[0].subject for p in explanation.paths}
    assert {"a", "b", "x"} <= starts
    assert "y" not in starts  # inferred excluded by default
    assert explanation.paths[0] in [
        (Triple("b", "leads_to", "c"),), (Triple("x", "leads_to", "c"),)]


def test_held_out_relational_accuracy_beats_baseline():
    type_triples, train, test = make_dataset(seed=0)
    model = FireOcean(n_per_block=128)
    model.observe(type_triples)
    model.train_readout(train, entities=OBJECTS)
    accuracy = model.accuracy(test)
    # Majority/chance baseline is 0.125; measured ~0.90 at seed 0.
    assert accuracy > 0.5


def test_prediction_explanation_is_structural_only():
    type_triples, train, test = make_dataset(seed=0)
    model = FireOcean(n_per_block=64)
    model.observe(type_triples)
    model.train_readout(train, entities=OBJECTS)
    predicted, scores, explanation = model.predict(
        test[0].subject, test[0].relation)
    assert predicted in OBJECTS
    assert scores.shape == (len(OBJECTS),)
    assert explanation.causal_claim is False


# --- formerly test_stage2.py ---

import numpy as np
import pytest

from fire_ocean import FireOcean, Triple, purity_score
from fire_ocean.dataset import ENTITIES, OBJECTS, RELATIONS, make_dataset
from fire_ocean.stage2 import RLSReadout, uncertainty_margin


def test_rls_learns_online_and_matches_batch_ballpark():
    type_triples, train, test = make_dataset(seed=0)
    model = FireOcean(n_per_block=128)
    model.observe(type_triples)
    model.enable_online(OBJECTS, forgetting=1.0)
    rng = np.random.default_rng(0)
    correct = [model.learn_online(train[i])
               for i in rng.permutation(len(train))]
    # Prequential accuracy rises over the stream.
    assert np.mean(correct[-30:]) > np.mean(correct[:30])
    # One RLS pass reaches the batch-ridge ballpark (measured 0.900).
    assert model.online_accuracy(test) > 0.7


def test_forgetting_factor_adapts_to_distribution_shift():
    type_triples, train, test = make_dataset(seed=0)
    shifted = [Triple(t.subject, t.relation,
                      OBJECTS[(OBJECTS.index(t.obj) + 1) % 8])
               for t in train]
    shifted_test = [Triple(t.subject, t.relation,
                           OBJECTS[(OBJECTS.index(t.obj) + 1) % 8])
                    for t in test]
    accuracies = {}
    for forgetting in (1.0, 0.98):
        model = FireOcean(n_per_block=128)
        model.observe(type_triples)
        model.enable_online(OBJECTS, forgetting=forgetting)
        rng = np.random.default_rng(0)
        order = rng.permutation(len(train))
        for _ in range(3):
            for i in order:
                model.learn_online(train[i])
        for i in order:  # 120 shifted samples
            model.learn_online(shifted[i])
        accuracies[forgetting] = model.online_accuracy(shifted_test)
    # Measured: lambda=1.0 stays at 0.000, lambda=0.98 reaches 1.000.
    assert accuracies[0.98] > accuracies[1.0] + 0.5


def test_rls_rejects_bad_forgetting():
    with pytest.raises(ValueError):
        RLSReadout(4, 2, forgetting=0.0)


def test_concepts_recover_latent_groups_better_than_shuffled():
    _, train, _ = make_dataset(seed=0)
    model = FireOcean(n_per_block=128)
    model.observe(train)  # no type triples: profile only
    assignments = model.form_concepts(ENTITIES, RELATIONS, k=8, seed=0)
    pred = [int(assignments[e].split("_")[1]) for e in ENTITIES]
    true = [i // 5 for i in range(len(ENTITIES))]
    purity = purity_score(true, pred)
    rng = np.random.default_rng(100)
    shuffled = np.mean([purity_score(rng.permutation(true), pred)
                        for _ in range(20)])
    # Measured purity 0.850 vs shuffled ~0.37.
    assert purity > shuffled + 0.25
    # Concepts are inferred triples, excluded from observed search.
    concept_triples = [t for t in model.graph.observations
                       if t.relation == "member_of_concept"]
    assert len(concept_triples) == len(ENTITIES)
    assert all(t.inferred for t in concept_triples)


def test_uncertainty_margin_orders_by_confidence():
    scores = np.array([[2.0, 0.0, -1.0], [0.51, 0.49, 0.0]])
    uncertainty = uncertainty_margin(scores)
    assert uncertainty[1] > uncertainty[0]


def _active_accuracy(seed, strategy, budget=24, init=8):
    type_triples, train, test = make_dataset(seed=seed)
    model = FireOcean(n_per_block=128)
    model.observe(type_triples)
    model.enable_online(OBJECTS, forgetting=1.0)
    rng = np.random.default_rng(seed)
    remaining = list(range(len(train)))
    for i in rng.choice(remaining, size=init, replace=False):
        model.learn_online(train[int(i)])
        remaining.remove(int(i))
    seen = init
    while seen < budget:
        if strategy == "curiosity":
            pick = max(remaining, key=lambda i: model.uncertainty(
                train[i].subject, train[i].relation))
        else:
            pick = remaining[int(rng.integers(len(remaining)))]
        model.learn_online(train[pick])
        remaining.remove(pick)
        seen += 1
    return model.online_accuracy(test)


def test_curiosity_beats_random_at_small_budget():
    # Measured over 8 seeds at n=24: curiosity 0.569 vs random 0.381.
    curiosity = np.mean([_active_accuracy(s, "curiosity")
                         for s in range(4)])
    random = np.mean([_active_accuracy(s, "random") for s in range(4)])
    assert curiosity > random


def test_zero_weight_trajectory_and_symbolic_prediction():
    type_triples, train, test = make_dataset(seed=0)
    model = FireOcean(n_per_block=128)
    model.observe(type_triples)
    model.observe(train)
    trajectory_acc = np.mean([
        model.predict_trajectory(t.subject, t.relation, train)[0] == t.obj
        for t in test])
    symbolic_acc = np.mean([
        model.predict_symbolic(t.subject, t.relation)[0] == t.obj
        for t in test])
    combined_acc = np.mean([
        model.predict_zero_weight(t.subject, t.relation, train)[0] == t.obj
        for t in test])
    # Measured: trajectory k=1 0.975, symbolic 1.000, chance 0.125.
    # No readout was trained in this test at all.
    assert trajectory_acc > 0.8
    assert symbolic_acc > 0.8
    assert combined_acc > 0.8
    assert model.online_readout is None


def test_zero_weight_without_type_still_beats_chance():
    _, train, test = make_dataset(seed=0)
    model = FireOcean(n_per_block=128)
    model.observe(train)
    accuracy = np.mean([
        model.predict_trajectory(t.subject, t.relation, train)[0] == t.obj
        for t in test])
    # Measured 0.750 without type context; chance is 0.125.
    assert accuracy > 0.4
    # Symbolic peer rule has no peers without type triples.
    assert model.predict_symbolic(test[0].subject,
                                  test[0].relation)[0] is None


# --- formerly test_stage3.py ---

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


# --- formerly test_stage4.py ---

import pytest

from fire_ocean.evolve import CHOICES, AgentConfig, evolve


def test_mutation_stays_within_discrete_choices():
    import numpy as np
    rng = np.random.default_rng(0)
    config = AgentConfig()
    for _ in range(50):
        config = config.mutate(rng)
        for name, choices in CHOICES.items():
            assert getattr(config, name) in choices


def test_evolution_refuses_overlapping_validation_and_test_seeds():
    with pytest.raises(ValueError):
        evolve(validation_seeds=(0, 100), test_seeds=range(5),
               generations=1, population=2, budget=16)


def test_evolution_logs_every_variant():
    result = evolve(validation_seeds=(100,), test_seeds=range(5),
                    generations=2, population=3, budget=32)
    assert len(result.log) == 6
    assert result.best_validation_score >= \
        result.default_validation_score - 1e-9
    assert any(record.survived for record in result.log)
    assert all(0.0 <= record.validation_score <= 1.0
               for record in result.log)


# --- formerly test_stage5.py ---

from fire_ocean.cycle import FireOceanAgent, RelationalWorld
from fire_ocean.dialogue import DialogueAgent


def _dialogue():
    world = RelationalWorld(seed=0)
    agent = FireOceanAgent(world.entities, world.relations,
                           world.objects, seed=0)
    return world, agent, DialogueAgent(agent)


def test_abstains_before_observing_anything():
    _, _, dialogue = _dialogue()
    reply = dialogue.respond("e2のr2は？")
    assert reply.understood and reply.abstained
    assert reply.text == "わからない"


def test_teach_by_telling_one_shot_recall():
    _, _, dialogue = _dialogue()
    dialogue.respond("e5のtypeはg0")
    reply = dialogue.respond("e5のtypeは？")
    assert not reply.abstained
    assert reply.predicted == "g0"


def test_english_templates():
    _, _, dialogue = _dialogue()
    dialogue.respond("the type of e5 is g0")
    reply = dialogue.respond("what is type of e5?")
    assert reply.predicted == "g0"


def test_unparseable_utterance_is_reported_honestly():
    _, _, dialogue = _dialogue()
    reply = dialogue.respond("今日の天気は？")
    # Parses as a template question about an unknown entity/relation;
    # the agent must abstain rather than invent an answer.
    assert reply.abstained or not reply.understood
    reply = dialogue.respond("こんにちは、元気ですか")
    assert not reply.understood


def test_taught_fact_helps_later_questions():
    world, agent, dialogue = _dialogue()
    agent.run(world, budget=64, checkpoints=(64,))
    # Teach e5's type; peer analogy can then use it.
    dialogue.respond("e5のtypeはg0")
    reply = dialogue.ask("e5", "r2")
    assert reply.predicted is not None


# --- formerly test_stage6.py ---

from fire_ocean.cycle import FireOceanAgent, RelationalWorld


def test_minimal_prior_predictor_never_uses_symbolic_rule():
    world = RelationalWorld(seed=0)
    agent = FireOceanAgent(world.entities, world.relations,
                           world.objects, seed=0, predictor="minimal")
    agent.run(world, budget=32, checkpoints=(32,))
    methods = {agent.predict(t.subject, t.relation).method
               for t in world.test}
    assert all("symbolic" not in method for method in methods)
    # Concepts are still formed by the system itself.
    assert set(agent.concepts) == set(world.entities)


# --- formerly test_graph_observation_precedence.py (PR #1) ---

from fire_ocean.graph import RelationGraph, Triple


def test_observation_supersedes_prior_inference():
    graph = RelationGraph()
    inferred = Triple("a", "rel", "b", inferred=True, confidence=0.4)
    observed = Triple("a", "rel", "b", inferred=False, confidence=1.0)

    graph.add(inferred)
    graph.add(observed)

    assert len(graph) == 1
    assert graph.outgoing("a") == [observed]
    assert graph.backward_paths("b").paths == ((observed,),)
    assert graph.observations == [inferred, observed]


def test_later_inference_does_not_downgrade_observation():
    graph = RelationGraph()
    observed = Triple("a", "rel", "b")
    inferred = Triple("a", "rel", "b", inferred=True, confidence=0.5)

    graph.add(observed)
    graph.add(inferred)

    assert graph.outgoing("a") == [observed]
    assert graph.backward_paths("b").paths == ((observed,),)


# --- graph/encoding hardening (2026-12-11 improvements) ---

from fire_ocean.encoding import HashEmbedder as _HashEmbedder


def test_graph_entity_relation_indexes_track_removal():
    graph = RelationGraph()
    graph.add_triple("a", "r1", "b")
    graph.add_triple("a", "r2", "c")
    assert graph.entities == {"a", "b", "c"}
    assert graph.relations == {"r1", "r2"}
    assert graph.remove("a", "r1", "b")
    assert graph.entities == {"a", "c"}
    assert graph.relations == {"r2"}
    assert graph.remove("a", "r2", "c")
    assert graph.entities == set()
    assert graph.relations == set()


def test_graph_rejects_whitespace_fields_and_bad_search_bounds():
    with pytest.raises(ValueError):
        Triple(" ", "r", "b")
    graph = RelationGraph()
    graph.add_triple("a", "r", "b")
    with pytest.raises(ValueError):
        graph.backward_paths("b", max_depth=0)
    with pytest.raises(ValueError):
        graph.backward_paths("b", max_paths=0)


def test_hash_embedder_validates_dim_and_bounds_cache():
    with pytest.raises(ValueError):
        _HashEmbedder(0)
    embedder = _HashEmbedder(8, cache_size=3)
    for token in "abcde":
        embedder.embed(token)
    assert len(embedder._cache) == 3
    # Eviction only costs a recompute: vectors stay deterministic.
    assert (embedder.embed("a") == _HashEmbedder(8).embed("a")).all()


def test_make_dataset_validates_n_test():
    with pytest.raises(ValueError):
        make_dataset(n_test=10_000)
