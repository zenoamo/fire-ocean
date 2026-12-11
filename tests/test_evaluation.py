"""Evaluation harnesses: stage 7 scorecard and generalization experiment.

Consolidated 2026-12-11 from: test_evaluate.py, test_generalization.py.
Test bodies are unchanged; section banners mark the original files.
"""


# --- formerly test_evaluate.py: Stage 7 evaluation harness: Koi's five criteria on the fixture. ---

import os
import subprocess
import sys
from pathlib import Path

from fire_ocean.evaluate import evaluate_stage7, format_scorecard

REPO = Path(__file__).resolve().parents[1]


def _by_name():
    return {c.name: c for c in evaluate_stage7().criteria}


def test_scorecard_covers_exactly_the_five_criteria():
    scorecard = evaluate_stage7()
    assert [c.name for c in scorecard.criteria] == [
        "Knowledge Acquisition", "Source Attribution",
        "Contradiction Detection", "Knowledge Revision",
        "Reproducibility"]
    assert scorecard.all_passed


def test_knowledge_acquisition_metrics():
    m = _by_name()["Knowledge Acquisition"].metrics
    assert m["unknown_terms"] == 4 and m["terms_learned"] == 4
    assert m["learned_fraction"] == 1.0
    assert m["triples_added"] == 14
    assert m["correct_triple_recall"] == 1.0
    assert m["verification_before"] == 0.75
    assert m["verification_after"] == 1.0


def test_source_attribution_metrics():
    m = _by_name()["Source Attribution"].metrics
    # 14 web-learned triples (human- and agent-found) + 1 human-taught.
    assert m["attribution_triples"] == 15
    assert m["attribution_exact"] == 1.0
    assert m["attribution_sources"] == 1.0
    assert m["attribution_who"] == 1.0


def test_contradiction_detection_and_revision_metrics():
    criteria = _by_name()
    d = criteria["Contradiction Detection"].metrics
    assert d["contradictions_flagged"] == 2
    assert d["contradiction_precision"] == 1.0
    assert d["contradiction_recall"] == 1.0
    r = criteria["Knowledge Revision"].metrics
    assert r["wrong_removed_fraction"] == 1.0
    assert r["correct_retained_fraction"] == 1.0
    assert r["verification_after"] > r["verification_before"]


def test_reproducibility_exact_equality():
    c = _by_name()["Reproducibility"]
    assert c.passed
    assert c.metrics["hash_equal"] == 1.0
    assert c.metrics["components_equal"] == c.metrics["components_total"]


def test_reproducibility_across_processes_and_hash_seeds():
    # Set iteration order varies with PYTHONHASHSEED; the scorecard
    # (including audit-log-dependent hashes) must not.
    outputs = []
    for seed in ("0", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        result = subprocess.run(
            [sys.executable, str(REPO / "examples" / "evaluate_stage7.py")],
            capture_output=True, text=True, env=env, timeout=60)
        assert result.returncode == 0, result.stderr
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1]
    assert "Overall: PASS (5/5 criteria)" in outputs[0]


def test_format_scorecard_lists_criteria_and_thresholds():
    text = format_scorecard(evaluate_stage7())
    for name in ("Knowledge Acquisition", "Source Attribution",
                 "Contradiction Detection", "Knowledge Revision",
                 "Reproducibility"):
        assert name in text
    assert text.count("threshold:") == 5
    assert "FAIL" not in text


# --- formerly test_generalization.py: Generalization experiment tests (reduced seeds for speed). ---

from fire_ocean.generalization import run_generalization


def test_generalization_structure():
    result = run_generalization(
        seeds=2, budgets=(24, 144), support_sizes=(0, 24),
        n_per_block=64)
    scores = result.scores

    unseen = scores["unseen_combinations"]
    assert unseen["peer_vote_symbolic"] > 0.9
    assert unseen["readout"] > result.chance["group_shift"]
    assert unseen["majority"] < unseen["readout"]

    entities = scores["unseen_entities"]
    # Transfer to unseen entities is carried by the supplied
    # type partition + hand-designed peer rule.
    assert entities["peer_vote_symbolic"] > 0.9
    assert entities["peer_vote_no_type_prior"] == 0.0
    assert entities["peer_vote_wrong_peer_relation"] == 0.0
    # Consistent relabeling preserves the partition, so shuffled
    # type labels do not hurt peer-vote: the prior that matters
    # is the partition, not the label names.
    assert entities["peer_vote_shuffled_type"] > 0.9
    assert entities["readout"] < entities["peer_vote_symbolic"]

    # Unseen relation: no support, no symbolic transfer; support
    # examples that cover the groups restore it.
    assert scores["unseen_relation_support_0"][
        "peer_vote_symbolic"] == 0.0
    assert scores["unseen_relation_support_24"][
        "peer_vote_symbolic"] > 0.9

    # Different structure family from scratch: all methods fail
    # at unseen combinations (measured limit, not a bug to hide).
    ring = scores["ring_unseen_combinations"]
    assert ring["peer_vote_symbolic"] < 0.1
    assert ring["readout"] < 0.1


# --- autonomy: partition self-discovery, schema transfer,
# --- self-improvement loop, planning (synthetic families) ---

from fire_ocean.autonomy import (SelfImprovingAgent,
                                 block_determinism,
                                 discover_partition, execute_plan,
                                 extract_schema, learn_transitions,
                                 peer_predict, plan, run_autonomy,
                                 transfer_schema)
from fire_ocean.generalization import (make_group_shift_world,
                                       make_ring_world, _split)


def test_partition_self_discovery_without_type_prior():
    world = make_group_shift_world(0)
    train, test = _split(world.task, 48, 100)
    truth = {t.subject: t.obj for t in world.type_triples}
    partition = discover_partition(train, world.entities, seed=0)
    # Block count is chosen by eigengap, not supplied.
    assert partition.k == 6
    assert partition.purity(truth) == 1.0
    correct = sum(
        peer_predict(train, partition.labels,
                     t.subject, t.relation)[0] == t.obj
        for t in test)
    assert correct == len(test)
    assert block_determinism(train, partition.labels) == 1.0


def test_partition_discovery_fails_honestly_on_ring():
    ring = make_ring_world(0)
    train, test = _split(ring.task, 48, 500)
    truth = {t.subject: t.obj for t in ring.type_triples}
    partition = discover_partition(train, ring.entities, seed=0)
    # Sectors are not block-deterministic; discovery must not
    # manufacture a clean partition or peer accuracy here.
    assert partition.purity(truth) < 0.7
    assert block_determinism(train, partition.labels) < 0.3


def test_schema_transfer_renamed_and_negative():
    world = make_group_shift_world(0)
    train, _ = _split(world.task, 48, 100)
    schema = extract_schema(train, world.entities)
    assert schema.block_deterministic
    # Renamed target: new entity/relation/object names, 5 groups.
    target = make_group_shift_world(
        7, n_entities=60, n_groups=5, offsets=(0, 2, 3, 4),
        prefix="x", relations=("alpha", "beta", "gamma", "delta"))
    t_train, t_test = _split(target.task, 60, 107)
    result = transfer_schema(schema, t_train, target.entities, t_test)
    assert result.applied and result.coverage > 0.9
    accuracy = sum(p == t.obj for p, t in
                   zip(result.predictions, t_test)) / len(t_test)
    assert accuracy > 0.9
    # Negative transfer guard: ring target is refused, not forced.
    ring = make_ring_world(0)
    r_train, r_test = _split(ring.task, 48, 500)
    refused = transfer_schema(schema, r_train, ring.entities, r_test)
    assert not refused.applied and refused.coverage == 0.0


def test_self_improving_loop_beats_fixed_structure():
    world = make_group_shift_world(0)
    train, test = _split(world.task, 48, 100)
    import numpy as np
    accuracies = {}
    for revise in (True, False):
        agent = SelfImprovingAgent(world.entities, seed=0,
                                   revise=revise)
        pool = list(train)
        rng = np.random.default_rng(1400)
        initial = agent.select(pool, 24, "random", rng)
        agent.observe(initial)
        pool = [t for t in pool if t not in initial]
        budget = 24
        while budget < 120 and pool:
            chosen = agent.select(pool, 8, "active", rng)
            agent.observe(chosen)
            pool = [t for t in pool if t not in chosen]
            budget += len(chosen)
        accuracies[revise] = agent.accuracy(test)
    assert accuracies[True] > 0.9
    assert accuracies[False] < 0.5


def test_planning_over_learned_ring_transitions():
    ring = make_ring_world(0)
    train, _ = _split(ring.task, 48, 500)
    transitions = learn_transitions(train, ring.entities)
    start, goal = ring.entities[0], ring.entities[20]
    path = plan(transitions, start, goal)
    assert path is not None
    assert execute_plan(transitions, start, path) == goal
    assert plan(transitions, start, start) == []


def test_run_autonomy_headline_numbers():
    results = run_autonomy(seeds=2)
    assert results["discovery_group"][
        "self_discovered_purity"] == 1.0
    assert results["discovery_group"][
        "self_discovered_peer_acc"] == 1.0
    assert results["transfer_renamed"]["accuracy"] > 0.9
    assert results["transfer_ring_negative"]["applied"] == 0.0
    assert results["loop_active_revise"]["acc_at_120"] > \
        results["loop_active_fixed_structure"]["acc_at_120"]
    assert results["loop_shift_adapt"]["acc_after_64"] > \
        results["loop_shift_no_adapt"]["acc_after_64"]
    assert results["planning_ring"]["bfs_success"] > 0.9


# --- autonomy round 2: sparse discovery, schema selection,
# --- noisy gates (synthetic families) ---

from fire_ocean.autonomy2 import (active_sparse_observation,
                                  fit_composition, fit_cyclic,
                                  make_tree_world, pairwise_f1,
                                  predict_composition,
                                  predict_cyclic, run_autonomy2,
                                  select_schema, sparse_partition,
                                  transfer_noisy)
from fire_ocean.autonomy import _noisy, _renamed_group_world


def test_sparse_active_observation_beats_random_at_64():
    world = make_group_shift_world(0)
    train, test = _split(world.task, 48, 100)
    truth = {t.subject: t.obj for t in world.type_triples}
    active = active_sparse_observation(
        train, world.entities, 64, seed=0)
    # Choice uses only (subject, relation); pool objects unseen.
    assert len(active) == 64
    part = sparse_partition(active, world.entities, seed=0)
    assert part.k == 6
    assert part.purity(truth) > 0.8
    assert pairwise_f1(part.labels, truth) > 0.7
    correct = sum(
        peer_predict(active, part.labels,
                     t.subject, t.relation)[0] == t.obj
        for t in test)
    assert correct / len(test) > 0.6


def test_cyclic_schema_solves_ring():
    ring = make_ring_world(0)
    train, test = _split(ring.task, 48, 500)
    schema = fit_cyclic(train, ring.entities)
    assert schema is not None
    assert schema.consistency == 1.0
    assert schema.injective
    preds = predict_cyclic(schema, ring.entities, test)
    assert all(p == t.obj for p, t in zip(preds, test))
    # Block world: objects are not entities, cyclic abstains.
    world = make_group_shift_world(0)
    g_train, _ = _split(world.task, 48, 100)
    assert fit_cyclic(g_train, world.entities) is None


def test_schema_selection_three_families():
    world = make_group_shift_world(0)
    train, test = _split(world.task, 48, 100)
    assert select_schema(train, world.entities, test,
                         seed=0).chosen == "block"
    ring = make_ring_world(0)
    r_train, r_test = _split(ring.task, 48, 500)
    choice = select_schema(r_train, ring.entities, r_test, seed=0)
    assert choice.chosen == "cyclic"
    assert choice.scores["cyclic_consistency"] == 1.0
    assert choice.scores["block_determinism"] < 0.3
    tree = make_tree_world(0)
    t_train, t_test = _split(tree.task, 40, 900)
    choice = select_schema(t_train, tree.entities, t_test, seed=0)
    assert choice.chosen == "composition"
    assert choice.scores["composition_score"] >= 0.5


def test_composition_transfer_renamed_tree():
    tree = make_tree_world(
        7, prefix="z", relations=("alpha", "beta", "gamma", "delta"))
    import numpy as np
    rng = np.random.default_rng(3)
    observed = [t for t in tree.task
                if t.relation in ("alpha", "delta")]
    queries = []
    for rel in ("beta", "gamma"):
        rel_triples = [t for t in tree.task if t.relation == rel]
        order = rng.permutation(len(rel_triples))
        observed += [rel_triples[i]
                     for i in order[:len(rel_triples) // 2]]
        queries += [rel_triples[i]
                    for i in order[len(rel_triples) // 2:]]
    schema = fit_composition(observed, tree.entities)
    assert schema is not None
    assert schema.base_relation == "alpha"
    preds = predict_composition(schema, queries)
    assert all(p == q.obj for p, q in zip(preds, queries))


def test_noisy_gate_and_margin_tradeoff():
    # Seed 1: seed 0's partition collapses entirely at 25%
    # noise (determinism 0.25); the 5-seed aggregate is in
    # run_autonomy2, this is a regression test.
    target = _renamed_group_world(1001)
    t_train, t_test = _split(target.task, 60, 1101)
    noisy = _noisy(t_train, target.objects, 0.25, 1301)
    strict = transfer_noisy(noisy, target.entities, t_test,
                            determinism_threshold=0.8, seed=1)
    loose = transfer_noisy(noisy, target.entities, t_test,
                           determinism_threshold=0.5, seed=1)
    # Lowering the gate recovers coverage under noise.
    assert loose.coverage >= strict.coverage
    assert loose.determinism < 0.8
    margin = transfer_noisy(noisy, target.entities, t_test,
                            determinism_threshold=0.0,
                            margin_threshold=3.0, seed=1)
    plain = transfer_noisy(noisy, target.entities, t_test,
                           determinism_threshold=0.0, seed=1)
    # Margin abstention trades coverage for conditional accuracy.
    assert margin.coverage < plain.coverage
    covered = [(p, q) for p, q in zip(margin.predictions, t_test)
               if p is not None]
    if covered:
        cond = sum(p == q.obj for p, q in covered) / len(covered)
        plain_covered = [(p, q) for p, q in
                         zip(plain.predictions, t_test)
                         if p is not None]
        plain_cond = sum(p == q.obj
                         for p, q in plain_covered) / len(plain_covered)
        assert cond >= plain_cond


def test_run_autonomy2_headline_numbers():
    results = run_autonomy2(seeds=1)
    assert results["sparse_active_constraint_64"]["peer_acc"] > \
        results["sparse_random_eigengap_64"]["peer_acc"]
    assert results["schema_ring"]["chosen_correct"] == 1.0
    assert results["schema_ring"]["accuracy"] == 1.0
    assert results["schema_group"]["chosen_correct"] == 1.0
    assert results["schema_tree"]["chosen_correct"] == 1.0
    assert results["transfer_tree_renamed"]["accuracy"] == 1.0
    assert results["noise_gate_0.5"]["coverage"] >= \
        results["noise_gate_0.8"]["coverage"]
