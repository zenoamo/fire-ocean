"""Protocol locks for the holdout measurement.

Family separation is not asserted.  A number from the grid
must not be copied into an expectation here.
"""

import inspect

from fire_ocean.graph import Triple
from fire_ocean.heldout_families import make_cycle_world, make_reflection_world
from fire_ocean.representation_holdout import (MEASURED, UNMEASURED,
                                               follow_arc, holdout_by_subject,
                                               measure_holdout, random_split,
                                               select_hypothesis)
from fire_ocean.structure_search import Hypothesis
import fire_ocean.representation_holdout as holdout


def _predict_none(subject: str, relation: str):
    del subject, relation
    return None


def _hyp(family: str, detail: str, factors: int,
         train_score: float, val_utility: float) -> Hypothesis:
    return Hypothesis(
        family=family, detail=detail, n_factors=factors,
        val_utility=val_utility, val_conditional=1.0,
        val_coverage=1.0, val_answered=4,
        train_score=train_score, allowed=True,
        predictor=_predict_none)


def test_module_does_not_name_evaluation_families():
    source = inspect.getsource(holdout)
    assert "heldout_families" not in source
    assert "reflection" not in source
    assert "discovered_rules" in source


def test_selection_uses_training_consistency_not_validation_utility():
    chosen = select_hypothesis([
        _hyp("merge", "k=8", 8, 1.0, 0.0),
        _hyp("translation", "8", 1, 0.5, 1.0),
    ])
    assert chosen is not None
    assert chosen.family == "merge"
    assert chosen.detail == "k=8"


def test_random_split_is_a_partition():
    world = make_cycle_world(200, n=6)
    train, held = random_split(world.task, 200, 0.5)
    assert train and held
    assert len(train) + len(held) == len(world.task)
    assert not set(train) & set(held)


def test_heldout_objects_do_not_change_the_selected_hypothesis():
    world = make_cycle_world(200, n=6)
    train, held = random_split(world.task, 200, 0.5)
    first = measure_holdout(train, held, world.entities, seed=200)
    scrambled = [Triple(item.subject, item.relation, "NO")
                 for item in held]
    second = measure_holdout(
        train, scrambled, world.entities, seed=200)
    assert first.status == MEASURED
    assert second.status == MEASURED
    assert first.selected is not None and second.selected is not None
    assert first.selected.detail == second.selected.detail
    assert first.selected.train_consistency == second.selected.train_consistency
    assert first.selected.heldout_consistency != second.selected.heldout_consistency
    assert first.discovered_rules == ()
    assert second.discovered_rules == ()


def test_singleton_merge_score_is_not_a_prediction():
    world = make_reflection_world(200)
    train, held = random_split(world.task, 200, 0.5)
    row = measure_holdout(train, held, world.entities, seed=200)
    assert row.status == MEASURED
    assert row.merge is not None
    if row.merge.n_factors == len(world.entities):
        assert row.merge.train_consistency >= 0.999
        assert row.merge.train_predictive == 0.0
        assert row.merge.heldout_consistency == 0.0
        assert row.merge.heldout_abstain == 1.0
        if row.selected is not None and row.selected.family == "merge":
            assert row.reproduced is True
            assert row.generalized is False


def test_unmeasured_is_not_a_failed_generalization():
    row = measure_holdout([], [Triple("a", "r", "b")], ["a", "b"], seed=200)
    assert row.status == UNMEASURED
    assert row.reproduced is None
    assert row.generalized is None


def test_arc_is_a_walk_and_subject_holdout_partitions():
    names = ["c0", "c1", "c2", "c3"]
    triples = [Triple(names[i], "step", names[(i + 1) % 4])
               for i in range(4)]
    arc = follow_arc(triples, "step", 4)
    assert arc == ["c0", "c1", "c2", "c3"]
    train, held = holdout_by_subject(triples, set(arc[2:]))
    assert {item.subject for item in held} == {"c2", "c3"}
    assert {item.subject for item in train} == {"c0", "c1"}


def test_rss_measurement_never_breaks_the_fit():
    from fire_ocean.representation_holdout import _rss_bytes
    value = _rss_bytes()
    assert value is None or value > 0
