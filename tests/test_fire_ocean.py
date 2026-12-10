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
