"""HARU provenance / dependency roots + closed gate bypass.

The user's image: source X produces evidence A and B (two
descriptions, not independent); source Y produces evidence C
(independent).  Independence is counted by dependency roots.
Also: HaruMemory.add is gated; there is no public ungated
append.
"""

import json
from dataclasses import replace

import pytest

from fire_ocean.haru_gate import (
    FAIL,
    HOLD,
    PASS,
    UNVERIFIED,
    admit_to_memory,
    validate_memory,
    validate_verification,
)
from fire_ocean.haru_memory import GateRefusal, HaruMemory
from fire_ocean.haru_provenance import (
    Observation,
    Provenance,
    ProvenanceNode,
    dependency_roots,
)
from fire_ocean.haru_reason import verify
from fire_ocean.haru_types import evidence_id_for


def obs(text, source=None, derived_from=()):
    return Observation(text, Provenance(
        source_id=source, derived_from=tuple(derived_from)))


def whole_id(text):
    return evidence_id_for(text, 0, len(text))


# -- Root model -------------------------------------------------------------

def test_same_source_two_records_one_root():
    nodes = [ProvenanceNode("A", Provenance(source_id="X")),
             ProvenanceNode("B", Provenance(source_id="X")),
             ProvenanceNode("C", Provenance(source_id="Y"))]
    analysis = dependency_roots(nodes)
    assert analysis.roots == {"source:X", "source:Y"}
    assert analysis.independence_count == 2
    assert analysis.unverified_record_ids == ()


def test_derived_republication_collapses_roots():
    nodes = [ProvenanceNode("A", Provenance(source_id="X")),
             ProvenanceNode("B", Provenance(
                 source_id="Y", derived_from=("A",)))]
    analysis = dependency_roots(nodes, ["A", "B"])
    # Y republishing X does not add a root.
    assert analysis.roots == {"source:X"}


def test_transitive_derivation():
    nodes = [ProvenanceNode("A", Provenance(source_id="X")),
             ProvenanceNode("B", Provenance(derived_from=("A",))),
             ProvenanceNode("C", Provenance(
                 source_id="Z", derived_from=("B",)))]
    assert dependency_roots(nodes, ["C"]).roots == {"source:X"}


def test_external_parent_siblings_collapse_unverified():
    nodes = [ProvenanceNode("A", Provenance(derived_from=("ext",))),
             ProvenanceNode("B", Provenance(derived_from=("ext",)))]
    analysis = dependency_roots(nodes)
    assert analysis.independence_count == 1
    assert set(analysis.unverified_record_ids) == {"A", "B"}
    assert analysis.verified_independence_count == 0


def test_unspecified_source_unverified_not_assumed():
    nodes = [ProvenanceNode("A"), ProvenanceNode("B")]
    analysis = dependency_roots(nodes)
    assert analysis.verified_independence_count == 0
    assert set(analysis.unverified_record_ids) == {"A", "B"}


def test_derivation_cycle_collapses():
    nodes = [ProvenanceNode("A", Provenance(derived_from=("B",))),
             ProvenanceNode("B", Provenance(derived_from=("A",)))]
    analysis = dependency_roots(nodes)
    assert analysis.independence_count == 1
    assert analysis.verified_independence_count == 0


# -- Acceptance by roots ----------------------------------------------------

def test_acceptance_same_source_twice_fails_gate():
    observations = [obs("扉は開いた。", "X"),
                    obs("朝、扉は開いた。", "X")]
    verdict = verify("扉は開いた。", observations)
    assert verdict.independent_support_count == 1
    assert verdict.accepted is False
    tampered = replace(verdict, accepted=True,
                       independent_support_count=2,
                       support_roots=("source:X", "source:Y"))
    report = validate_verification(tampered, observations)
    assert report.decision == FAIL
    assert report.check("independence_accounting").status == FAIL


def test_acceptance_derived_republication_not_independent():
    original = "扉は開いた。"
    observations = [
        obs(original, "X"),
        obs("朝、扉は開いた。", "Y",
            derived_from=(whole_id(original),))]
    verdict = verify("扉は開いた。", observations)
    assert verdict.support_roots == ("source:X",)
    assert verdict.accepted is False
    tampered = replace(verdict, accepted=True,
                       independent_support_count=2)
    assert validate_verification(
        tampered, observations).decision == FAIL


def test_acceptance_independent_sources_passes():
    # Distinct untimed texts: a timed observation (朝、...)
    # must not support an untimed hypothesis.
    observations = [obs("扉は開いた。", "X"),
                    obs("扉が開いた。", "Y")]
    verdict = verify("扉は開いた。", observations)
    assert verdict.accepted is True
    assert verdict.support_roots == ("source:X", "source:Y")
    assert validate_verification(
        verdict, observations).decision == PASS


def test_acceptance_unspecified_provenance_unverified():
    observations = ["扉は開いた。", "朝、扉は開いた。"]
    verdict = verify("扉は開いた。", observations)
    assert verdict.accepted is False
    assert verdict.independent_support_count == 0
    # Even a verdict claiming acceptance cannot PASS the gate:
    # independence is UNVERIFIED (count honestly reported) ...
    claimed = replace(verdict, accepted=True)
    report = validate_verification(claimed, observations)
    assert report.decision == UNVERIFIED
    assert report.check("independence_accounting").status == \
        UNVERIFIED
    # ... and inflating the count is a FAIL.
    inflated = replace(verdict, accepted=True,
                       independent_support_count=2)
    assert validate_verification(
        inflated, observations).decision == FAIL


# -- Memory provenance ------------------------------------------------------

def test_memory_same_text_different_sources_separate_records():
    m = HaruMemory()
    a = m.add("扉は開いた。", source_id="X")
    b = m.add("扉は開いた。", source_id="Y")
    assert not a.is_duplicate and not b.is_duplicate
    assert m.stats()["sources"] == 2
    assert m.stats()["verified_dependency_roots"] == 2
    rows = m.query("扉")
    assert [r["dependency_roots"] for r in rows] == \
        [["source:X"], ["source:Y"]]


def test_memory_same_text_same_source_duplicate():
    m = HaruMemory()
    m.add("扉は開いた。", source_id="X")
    dup = m.add("扉は開いた。", source_id="X")
    assert dup.is_duplicate
    assert m.stats()["verified_dependency_roots"] == 1


def test_memory_derived_record_inherits_root():
    m = HaruMemory()
    a = m.add("扉は開いた。", source_id="X")
    m.add("扉は開いた。", source_id="Y",
          derived_from=(a.evidence_id,),
          origin_note="republication of X")
    assert m.stats()["verified_dependency_roots"] == 1
    rows = m.query("扉")
    assert rows[1]["dependency_roots"] == ["source:X"]
    assert rows[1]["provenance"]["origin_note"] == \
        "republication of X"


def test_checkpoint_round_trip_preserves_provenance():
    m = HaruMemory()
    a = m.add("扉は開いた。", source_id="X")
    m.add("扉は開いた。", source_id="Y")
    m.add("窓は開いた。", source_id="Z",
          derived_from=(a.evidence_id,))
    # Same text also recorded by Y: bare evidence_id would be
    # ambiguous, so the correction names X's record_id.
    m.add_correction(a.record_id, "扉は開かなかった。",
                     source_id="X")
    checkpoint = m.checkpoint()
    restored = HaruMemory.restore(
        json.loads(m.checkpoint_json()))
    assert restored.checkpoint() == checkpoint
    assert restored.history() == m.history()
    assert restored.stats() == m.stats()


def test_validate_memory_provenance_check():
    m = HaruMemory()
    m.add("扉は開いた。", source_id="X")
    report = validate_memory(m)
    assert report.decision == PASS
    assert report.check("provenance").status == PASS


# -- Closed bypass ----------------------------------------------------------

def test_add_held_text_refused_memory_unchanged():
    m = HaruMemory()
    m.add("猫は動物だ。", source_id="X")
    before = m.checkpoint()
    with pytest.raises(GateRefusal) as excinfo:
        m.add("彼は来るかもしれない。")
    assert excinfo.value.report.decision == HOLD
    assert m.checkpoint() == before


def test_add_clean_text_admitted():
    m = HaruMemory()
    record = m.add("猫は動物だ。")
    assert record.sequence == 0
    assert m.stats()["records"] == 1
    # Unspecified provenance: admitted, independence unverified.
    assert m.stats()["unverified_records"] == 1


def test_add_self_derivation_refused():
    m = HaruMemory()
    text = "扉は開いた。"
    with pytest.raises(GateRefusal) as excinfo:
        m.add(text, source_id="X",
              derived_from=(whole_id(text),))
    assert excinfo.value.report.decision == FAIL
    assert m.stats()["records"] == 0


def test_correction_gated():
    m = HaruMemory()
    old = m.add("扉は開いた。", source_id="X")
    before = m.checkpoint()
    with pytest.raises(GateRefusal):
        m.add_correction(old.evidence_id,
                         "彼は来るかもしれない。")
    assert m.checkpoint() == before
    fixed = m.add_correction(old.evidence_id,
                             "扉は開かなかった。", source_id="X")
    assert fixed.supersedes == old.record_id


def test_restore_rejects_held_checkpoint_record():
    checkpoint = {
        "format": "haru-memory-v1",
        "records": [{
            "sequence": 0,
            "evidence_id": whole_id("彼は来るかもしれない。"),
            "source_text": "彼は来るかもしれない。",
            "supersedes": None,
            "duplicate_of": None,
        }],
    }
    with pytest.raises(ValueError):
        HaruMemory.restore(checkpoint)


def test_admit_to_memory_with_provenance():
    m = HaruMemory()
    report = admit_to_memory(m, "扉は開いた。", source_id="X")
    assert report.decision == PASS and report.admitted
    assert m.records[0].provenance.source_id == "X"
    refused = admit_to_memory(m, "彼は来るかもしれない。",
                              source_id="X")
    assert refused.decision == HOLD and not refused.admitted
    assert m.stats()["records"] == 1
