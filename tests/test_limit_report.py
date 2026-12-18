"""Instrument tests for the residual-law scan.

These do not assert a separation between evaluation families.
That separation is a measurement, and freezing it here would
turn the result into a target.
"""

import inspect

from fire_ocean.graph import Triple
from fire_ocean.limit_report import residual_scan
import fire_ocean.limit_report as limit_report
import fire_ocean.structure_search as structure_search


def _cycle(names: list[str], relation: str) -> list[Triple]:
    triples = []
    for index, source in enumerate(names):
        triples.append(Triple(
            source, relation, names[(index + 1) % len(names)]))
    return triples


def test_module_does_not_know_evaluation_families():
    source = inspect.getsource(limit_report)
    assert "heldout_families" not in source
    assert "reflection" not in source
    assert "dihedral" not in source
    search = inspect.getsource(structure_search)
    assert "limit_report" not in search
    assert "heldout_families" not in search


def test_length_two_misses_a_3_cycle_and_length_three_sees_it():
    names = ["a", "b", "c"]
    triples = _cycle(names, "rot")
    short = residual_scan(triples, names, max_length=2)
    assert short.has_exact(3) is False
    assert short.laws == ()
    long = residual_scan(triples, names, max_length=3)
    assert long.has_exact(3) is True
    assert long.shortest(3) == 3


def test_involution_is_length_two_and_not_length_one():
    triples = [Triple("a", "swap", "b"), Triple("b", "swap", "a")]
    once = residual_scan(triples, ["a", "b"], max_length=1)
    twice = residual_scan(triples, ["a", "b"], max_length=2)
    assert once.has_exact(2) is False
    assert twice.has_exact(2) is True
    assert twice.shortest(2) == 2
    assert "swap swap" in [law.text() for law in twice.laws]


def test_definitional_cancellation_is_excluded_unless_requested():
    names = ["a", "b", "c"]
    triples = _cycle(names, "rot")
    plain = residual_scan(triples, names, max_length=2)
    flagged = residual_scan(
        triples, names, max_length=2, count_definitional=True)
    assert plain.has_exact(3) is False
    assert flagged.has_exact(3) is True
    assert any(law.definitional for law in flagged.laws)
    assert all(not law.definitional for law in plain.laws)


def test_partial_involution_does_not_count_as_total():
    triples = [Triple("a", "swap", "b"), Triple("b", "swap", "a")]
    scan = residual_scan(
        triples, ["a", "b", "c", "d"], max_length=2)
    assert scan.has_exact(4) is False
    assert scan.has_exact(2) is True
    assert scan.best_verified == 2


def test_one_disagreement_removes_the_exact_law():
    triples = [Triple("a", "swap", "b"), Triple("b", "swap", "c"),
               Triple("c", "swap", "a")]
    # Not an involution: a three-cycle under the name swap.
    scan = residual_scan(triples, ["a", "b", "c"], max_length=2)
    assert scan.has_exact(3) is False
    assert scan.best_total_holds < 3


def test_conflicted_relation_is_dropped():
    triples = [Triple("a", "f", "b"), Triple("a", "f", "c")]
    scan = residual_scan(triples, ["a", "b", "c"], max_length=2)
    assert scan.conflicts == ("f",)
    assert scan.laws == ()
    assert scan.n_words_tested == 0


def test_inferred_triples_are_not_observations():
    triples = [Triple("a", "swap", "b", inferred=True),
               Triple("b", "swap", "a", inferred=True)]
    scan = residual_scan(triples, ["a", "b"], max_length=2)
    assert scan.laws == ()


def test_same_triples_scan_the_same_way():
    triples = _cycle(["a", "b", "c", "d"], "rot")
    first = residual_scan(triples, ["a", "b", "c", "d"], max_length=3)
    second = residual_scan(list(reversed(triples)),
                           ["d", "c", "b", "a"], max_length=3)
    assert first.laws == second.laws
    assert first.best_total_holds == second.best_total_holds
