"""Label rules for the limit diagnosis.  Frozen evaluations are untouched.

Family names are not branches in the diagnosis module.  The
reflection and bitflip checks below are regressions of the
existing class, not new gates.
"""

import inspect

from fire_ocean.graph import Triple
from fire_ocean.heldout_families import (make_bitflip_world,
                                         make_reflection_world)
from fire_ocean.limit_diagnosis import (CONTRADICTED,
                                        INSUFFICIENT_EVIDENCE,
                                        CLASS_INEXPRESSIBLE, SUPPORTED,
                                        UNKNOWN, UNIDENTIFIED, WORD_LENGTH,
                                        diagnose, diagnose_result)
from fire_ocean.limit_report import observation_coverage
from fire_ocean.structure_search import SearchResult, split_three
import fire_ocean.limit_diagnosis as limit_diagnosis
import fire_ocean.structure_search as structure_search


def _rejected() -> SearchResult:
    return SearchResult(
        accepted=False, family=None, detail="", predictions=[],
        uncertainty=[], val_utility=0.0, majority_utility=0.0,
        test_accuracy=0.0, test_conditional=0.0, test_coverage=0.0,
        test_utility=0.0, posterior_gap=0.0, hypotheses=[])


def _cycle(names: list[str], relation: str) -> list[Triple]:
    triples = []
    for index, source in enumerate(names):
        triples.append(Triple(
            source, relation, names[(index + 1) % len(names)]))
    return triples


def test_diagnosis_does_not_know_evaluation_families():
    source = inspect.getsource(limit_diagnosis)
    assert "heldout_families" not in source
    assert "reflection" not in source
    assert "order4" not in source
    assert WORD_LENGTH == 3
    search = inspect.getsource(structure_search)
    assert "limit_diagnosis" not in search


def test_coverage_counts_missing_pairs_and_unobserved_names():
    triples = [Triple("a", "swap", "b"), Triple("b", "swap", "a")]
    coverage = observation_coverage(
        triples, ["a", "b", "c", "d"], known_relations=("swap", "other"))
    assert coverage.relations == (
        type(coverage.relations[0])("swap", 2, 2),)
    assert coverage.unobserved == ("other",)
    assert coverage.total is False
    assert coverage.min_defined == 2


def test_partial_identity_is_insufficient_and_not_out_of_class():
    triples = [Triple("a", "swap", "b"), Triple("b", "swap", "a")]
    entities = ["a", "b", "c", "d"]
    with_coverage = diagnose_result(
        _rejected(), triples, entities, known_relations=("swap",))
    without = diagnose_result(
        _rejected(), triples, entities, known_relations=("swap",),
        use_coverage=False)
    assert with_coverage.status == INSUFFICIENT_EVIDENCE
    assert without.status == UNKNOWN
    assert "missing" in without.confidence_note
    assert "total observation" not in without.confidence_note
    assert with_coverage.exact_laws == ()
    assert with_coverage.best_fragment_verified == 2
    assert with_coverage.confidence_assigned is False
    assert with_coverage.discovered_rules == ()
    assert "no value" in with_coverage.confidence_note


def test_a_total_identity_does_not_make_the_class_inexpressible():
    triples = [Triple("a", "swap", "b"), Triple("b", "swap", "a"),
               Triple("c", "swap", "d"), Triple("d", "swap", "c")]
    entities = ["a", "b", "c", "d"]
    diagnosis = diagnose_result(
        _rejected(), triples, entities, known_relations=("swap",))
    no_coverage = diagnose_result(
        _rejected(), triples, entities, known_relations=("swap",),
        use_coverage=False)
    assert diagnosis.status != "OUT_OF_CLASS"
    assert no_coverage.status != "OUT_OF_CLASS"
    assert diagnosis.fit_rejected is True
    assert "swap swap" in diagnosis.exact_laws
    assert diagnosis.expressibility != CLASS_INEXPRESSIBLE or (
        diagnosis.max_class_consistency is not None
        and diagnosis.max_class_consistency < 0.999)
    assert "word scan not used" in diagnosis.expressibility_basis
    assert diagnosis.discovered_rules == ()
    assert diagnosis.confidence_assigned is False


def test_conflict_outranks_a_total_identity():
    triples = [Triple("a", "swap", "b"), Triple("a", "swap", "c"),
               Triple("b", "swap", "a"), Triple("c", "swap", "d"),
               Triple("d", "swap", "c")]
    diagnosis = diagnose_result(
        _rejected(), triples, ["a", "b", "c", "d"],
        known_relations=("swap",))
    assert diagnosis.status == CONTRADICTED
    assert diagnosis.conflicts == ("swap",)


def test_validation_disagreement_on_a_total_map_is_contradicted():
    names = ["a", "b", "c", "d", "e"]
    row = {
        "family": "translation", "detail": "5", "n_factors": 1,
        "val_utility": -1.0, "val_conditional": 0.0, "val_coverage": 1.0,
        "val_answered": 3, "train_score": 1.0, "allowed": True,
    }
    result = _rejected()
    result.hypotheses = [row]
    diagnosis = diagnose_result(
        result, _cycle(names, "rot"), names, known_relations=("rot",))
    assert diagnosis.status == CONTRADICTED
    assert diagnosis.contradicted == (("translation", "5"),)
    assert diagnosis.exact_laws == ()
    assert diagnosis.coverage_total is True


def test_two_passing_hypotheses_are_unidentified():
    def row(detail: str, utility: float) -> dict:
        return {
            "family": "translation", "detail": detail, "n_factors": 1,
            "val_utility": utility, "val_conditional": 1.0,
            "val_coverage": 1.0, "val_answered": 4, "train_score": 1.0,
            "allowed": True,
        }
    result = _rejected()
    result.accepted = True
    result.family = "translation"
    result.detail = "8"
    result.posterior_gap = 0.6
    result.hypotheses = [row("8", 1.0), row("4x2", 0.9)]
    names = ["a", "b", "c", "d"]
    triples = [Triple("a", "swap", "b"), Triple("b", "swap", "a"),
               Triple("c", "swap", "d"), Triple("d", "swap", "c")]
    diagnosis = diagnose_result(
        result, triples, names, known_relations=("swap",))
    assert diagnosis.status == UNIDENTIFIED
    assert diagnosis.confidence_assigned is False
    assert diagnosis.class_accepted is True
    assert len(diagnosis.passing) == 2


def test_probe_labels_do_not_change_the_status():
    world = make_reflection_world(0)
    train, val, probe = split_three(world.task, 0, 0.6, 0.2)
    original, _ = diagnose(
        train, val, world.entities, probe=probe, seed=0,
        known_relations=world.relations)
    scrambled = [Triple(t.subject, t.relation, "zzz") for t in probe]
    other, _ = diagnose(
        train, val, world.entities, probe=scrambled, seed=0,
        known_relations=world.relations)
    assert original.status == other.status
    assert original.exact_laws == other.exact_laws
    assert original.fragment_laws == other.fragment_laws
    assert original.min_defined == other.min_defined
    assert original.passing == other.passing
    assert original.gate_mirror_ok
    assert original.class_accepted is False
    assert original.status == INSUFFICIENT_EVIDENCE
    assert original.expressibility == "UNCLASSIFIED"
    full, _ = diagnose(
        train, val, world.entities, observed=list(world.task),
        probe=probe, seed=0, known_relations=world.relations)
    assert full.fit_rejected is True
    assert full.status != "OUT_OF_CLASS"
    assert full.expressibility != CLASS_INEXPRESSIBLE or (
        "word scan not used" in full.expressibility_basis)
    assert full.exact_laws
    bit = make_bitflip_world(0)
    btrain, bval, bprobe = split_three(bit.task, 0, 0.6, 0.2)
    accepted, _ = diagnose(
        btrain, bval, bit.entities, probe=bprobe, seed=0,
        known_relations=bit.relations)
    assert accepted.class_accepted is True
    assert accepted.status in (SUPPORTED, UNIDENTIFIED)
    assert accepted.expressibility != CLASS_INEXPRESSIBLE
    if accepted.status == SUPPORTED:
        assert accepted.confidence_assigned is True
        assert accepted.fit_rejected is False


def test_acceptance_bit_does_not_change_expressibility():
    triples = [Triple("a", "swap", "b"), Triple("b", "swap", "a"),
               Triple("c", "swap", "d"), Triple("d", "swap", "c")]
    entities = ["a", "b", "c", "d"]
    rejected = diagnose_result(
        _rejected(), triples, entities, known_relations=("swap",), seed=1)
    accepted = _rejected()
    accepted.accepted = True
    accepted.family = "translation"
    accepted.detail = "2x2"
    other = diagnose_result(
        accepted, triples, entities, known_relations=("swap",), seed=1)
    assert rejected.expressibility == other.expressibility
    assert rejected.max_class_consistency == other.max_class_consistency
    assert rejected.fit_rejected is True
    assert other.fit_rejected is False


def test_rejected_cycle_is_not_class_inexpressible():
    """Seed 3 is the known split the class rejects.

    The complete observation is a cycle, which the declared
    class can represent.  A short identity on that map must
    not be reported as CLASS_INEXPRESSIBLE.
    """
    from fire_ocean.heldout_families import make_cycle_world
    world = make_cycle_world(3)
    train, val, probe = split_three(world.task, 3, 0.6, 0.2)
    full, result = diagnose(
        train, val, world.entities, observed=list(world.task),
        probe=probe, seed=3, known_relations=world.relations)
    assert result.accepted is False
    assert full.fit_rejected is True
    assert full.exact_laws
    assert full.expressibility != CLASS_INEXPRESSIBLE
    assert full.discovered_rules == ()
