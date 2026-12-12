"""Weakness-elimination round.  Frozen evaluations are not touched.

Synthetic families live in ``heldout_families`` and are not
imported by ``structure_search``.  Assertions that record a
failure (cycle seed 3, information gain at budget 4, two-fold
validation, real-prose abstention) are part of the result.
"""

import inspect

from fire_ocean.evidence_book import EvidenceBook, intervention_report
from fire_ocean.graph import Triple
from fire_ocean.heldout_families import (make_bitflip_world,
                                         make_cycle_world,
                                         make_random_maps,
                                         make_reflection_world,
                                         make_torus_world)
from fire_ocean.structure_search import (invariant_factorizations,
                                         observe_eig, search_structure,
                                         split_three)
from fire_ocean.text_transfer import memory_from_text, run_text_transfer
from fire_ocean.weakness import (_eval_world, _old_schema_accuracy,
                                 ablation_report, evaluate_configuration,
                                 observation_report,
                                 select_configuration)
import fire_ocean.structure_search as structure_search


def test_searcher_does_not_import_heldout_families():
    source = inspect.getsource(structure_search)
    assert "heldout_families" not in source
    assert invariant_factorizations(6) == [(6,)]
    assert (8,) in invariant_factorizations(8)
    assert (2, 2, 2) in invariant_factorizations(8)
    assert (4, 4) in invariant_factorizations(16)
    assert (2, 4) not in invariant_factorizations(8)


def test_bitflip_and_torus_are_outside_the_old_menu():
    bit = _eval_world(make_bitflip_world(0), 0)
    assert bit.accepted and bit.family == "translation"
    assert bit.detail == "2x2x2"
    assert bit.test_conditional == 1.0
    assert bit.test_accuracy == 1.0
    assert _old_schema_accuracy(make_bitflip_world(0), 0) == 0.0
    torus = _eval_world(make_torus_world(0), 0)
    assert torus.accepted and torus.detail == "4x4"
    assert torus.test_conditional == 1.0
    assert torus.test_accuracy > _old_schema_accuracy(
        make_torus_world(0), 0)


def test_probe_labels_do_not_change_the_choice():
    world = make_bitflip_world(0)
    train, val, probe = split_three(world.task, 0, 0.6, 0.2)
    original = search_structure(train, val, probe, world.entities)
    scrambled = [Triple(t.subject, t.relation, "nope") for t in probe]
    other = search_structure(train, val, scrambled, world.entities)
    assert original.family == other.family
    assert original.detail == other.detail
    assert original.predictions == other.predictions


def test_unsupported_families_are_rejected():
    for maker in (make_reflection_world, make_random_maps):
        result = _eval_world(maker(0), 0)
        assert not result.accepted
        assert result.predictions == [None] * len(result.predictions)
        assert all(u == 1.0 for u in result.uncertainty)


def test_cycle_is_recovered_and_one_split_abstains():
    solved = _eval_world(make_cycle_world(0), 0)
    assert solved.accepted and solved.detail == "8"
    assert solved.test_accuracy == 1.0
    # Nine training edges on this seed do not determine the
    # validation edges, so the gate abstains.  The old cyclic
    # fitter still solves it because it fits on train+validation.
    missed = _eval_world(make_cycle_world(3), 3)
    assert not missed.accepted
    assert missed.test_accuracy == 0.0
    assert _old_schema_accuracy(make_cycle_world(3), 3) == 1.0


def test_group_shift_still_selects_a_block():
    from fire_ocean.generalization import make_group_shift_world
    world = make_group_shift_world(0, n_entities=18, n_groups=3)
    result = _eval_world(world, 0)
    assert result.accepted and result.family == "block"
    assert result.test_conditional == 1.0
    assert result.test_accuracy > _old_schema_accuracy(
        make_random_maps(0), 0)


def test_prior_ablation_on_group_and_bitflip():
    report = ablation_report(0)
    group = report["group"]
    assert group["spectral_plus_peer"] > 0.9
    assert group["coloring_plus_peer"] > 0.9
    assert group["merge_plus_lookup"] < group["spectral_plus_peer"]
    assert group["random_partition_plus_peer"] < 0.3
    assert group["majority_no_peer"] < 0.4
    assert group["translation_no_peer"] < 0.2
    bit = report["bitflip"]
    assert bit["translation_no_peer"] > 0.9
    assert bit["spectral_plus_peer"] < 0.2
    assert bit["coloring_plus_peer"] < 0.2
    assert bit["majority_no_peer"] < 0.2


def test_information_gain_loses_at_budget_4_and_wins_at_8():
    report = observation_report(seeds=(0, 1, 2), budgets=(4, 8))
    low = report["budget_4"]
    high = report["budget_8"]
    # At the smallest budget the gain is often zero and the
    # coverage fallback does not beat the existing rule.
    assert low["eig"] <= low["random"]
    assert low["eig"] <= low["cover_bridge"]
    assert high["eig"] > high["random"]
    assert high["eig"] >= high["cover_bridge"]


def test_eig_first_query_ignores_objects():
    world = make_bitflip_world(0)
    pool = list(world.task)
    first = observe_eig(pool, world.entities, 1)[0]
    scrambled = [Triple(t.subject, t.relation, f"o{i}")
                 for i, t in enumerate(pool)]
    other = observe_eig(scrambled, world.entities, 1)[0]
    assert (first.subject, first.relation) == (
        other.subject, other.relation)


def test_evidence_copies_contradictions_and_intervention():
    book = EvidenceBook()
    assert book.add("term", "is_a", "wrong", "a", "0")
    for copy in range(1, 5):
        assert not book.add("term", "is_a", "wrong", "a", str(copy))
    assert book.duplicates_ignored == 4
    assert book.independent_support("term", "is_a", "wrong") == 1
    book.add("term", "is_a", "right", "b", "0")
    assert book.predict("term", "is_a")[0] is None
    assert len(book.contradictions()) == 1
    book.add("term", "is_a", "right", "c", "0")
    assert book.predict("term", "is_a") == ("right", 2 / 3)
    assert book.causal_claim is False
    observational = (
        [{"rain": 1, "umbrella": 1} for _ in range(4)]
        + [{"rain": 0, "umbrella": 0} for _ in range(4)])
    intervened = [
        {"rain": 1, "umbrella": 1}, {"rain": 1, "umbrella": 1},
        {"rain": 0, "umbrella": 1}, {"rain": 0, "umbrella": 1}]
    report = intervention_report(
        observational, intervened, "rain", "umbrella", "umbrella")
    assert report["causal_claim"] is False
    assert report["observational_association"] == 1.0
    assert report["intervened_association"] == 0.0
    assert report["survives_intervention"] is False


def test_text_transfer_does_not_read_gold_and_abstains():
    class _Passage:
        def __init__(self):
            self.text = "東京は日本の首都である。"
            self.topic = "東京"
            self.gold = (Triple("SECRET", "is_a", "HIDDEN"),)

    memory = memory_from_text([_Passage()])
    assert ("SECRET", "is_a") not in memory.by_pair
    assert "HIDDEN" not in {
        obj for counter in memory.by_pair.values() for obj in counter}
    result = run_text_transfer()
    assert result["split"]["n_test"] == 4
    assert result["split"]["subject_overlap"] == 0
    memory_row = result["test_memory_gold"]
    majority_row = result["test_majority_gold"]
    assert memory_row["abstain_rate"] > majority_row["abstain_rate"]
    assert memory_row["utility"] >= majority_row["utility"]
    assert memory_row["unsupported"] == 0


def test_self_improvement_never_sees_the_test_seeds():
    log = select_configuration(0)
    assert log.validation_seeds == (0,)
    assert log.chosen.max_factors is None
    assert log.scores["all_abelian_groups"] > log.scores[
        "initial_cyclic_only"]
    assert log.scores["no_structure"] < log.scores["all_abelian_groups"]
    # The test seed is applied only after selection returns.
    metrics = evaluate_configuration(log.chosen, (10,))
    assert 10 not in log.validation_seeds
    assert metrics["conditional"] == 1.0
    assert metrics["accuracy"] > 0.9
