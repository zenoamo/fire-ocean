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
