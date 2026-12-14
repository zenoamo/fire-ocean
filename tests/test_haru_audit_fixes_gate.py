"""Regression tests for the HARU gate/memory/provenance audit.

Findings A-J: gate recomputation, verification recomputation,
derived_from root inflation, cycle order dependence, correction
semantics, provenance/checkpoint type validation, claimless
admission, gate robustness, cue-helper migration, and
texts_processed honesty.  Invented sentences only.
"""

import copy
import json
import random
from dataclasses import replace

import pytest

from fire_ocean.haru_gate import (
    FAIL,
    HOLD,
    NA,
    PASS,
    UNVERIFIED,
    admit_to_memory,
    gate_observation,
    validate_language_result,
    validate_memory,
    validate_structure,
    validate_verification,
)
from fire_ocean.haru_language import analyze
from fire_ocean.haru_memory import GateRefusal, HaruMemory
from fire_ocean.haru_provenance import (
    Observation,
    Provenance,
    ProvenanceNode,
    dependency_roots,
    record_dependency_roots,
)
from fire_ocean.haru_reason import verify
from fire_ocean.haru_structure import (
    Entity,
    HaruStructure,
    organize,
)
from fire_ocean.haru_types import (
    AssertedClaim,
    RelationProposal,
    SourceSpan,
    evidence_id_for,
)


def whole_id(text):
    return evidence_id_for(text, 0, len(text))


def obs(text, source=None, derived_from=()):
    return Observation(text, Provenance(
        source_id=source, derived_from=tuple(derived_from)))


# -- A. Gate recomputation ---------------------------------------------------

def test_language_claim_omission_fails():
    text = "猫は動物だ。犬は動物だ。"
    result = analyze(text)
    tampered = replace(result, claims=result.claims[:1])
    assert validate_language_result(text, tampered).decision == FAIL


def test_language_kind_rename_to_fact_fails():
    text = "猫は動物だ。"
    result = analyze(text)
    claim = replace(result.claims[0], kind="fact")
    report = validate_language_result(
        text, replace(result, claims=(claim,)))
    assert report.decision == FAIL


def test_unknown_kind_renamed_to_fact_fails():
    text = "あれ。"
    result = analyze(text)
    assert result.unknowns
    claim = replace(result.claims[0], kind="fact")
    tampered = replace(result, claims=(claim,),
                       unknowns=(claim,))
    assert validate_language_result(text, tampered).decision == FAIL


def test_span_trimming_to_drop_hearsay_cue_fails():
    text = "天気予報によると、明日は雨らしい。"
    result = analyze(text)
    start = text.index("明日")
    end = text.index("雨") + 1
    trimmed = AssertedClaim(
        span=SourceSpan(start, end, text[start:end]),
        evidence_id=evidence_id_for(text, start, end),
        subject="明日", predicate="だ", object="雨")
    tampered = replace(result, claims=(trimmed,), ambiguous=(),
                       relation_proposals=())
    assert validate_language_result(text, tampered).decision == FAIL


def test_fabricated_pronoun_resolution_fails():
    text = "猫が庭にいた。それは大きかった。"
    result = analyze(text)
    assert result.unresolved_references
    resolved = replace(result.claims[1], subject="猫")
    tampered = replace(
        result, claims=(result.claims[0], resolved),
        unresolved_references=())
    assert validate_language_result(text, tampered).decision == FAIL


def test_fabricated_relation_proposal_fails():
    text = "猫は動物だ。犬は動物だ。"
    result = analyze(text)
    proposal = RelationProposal(
        relation="reports",
        source_evidence_id=result.claims[0].evidence_id,
        target_evidence_id=result.claims[1].evidence_id,
        cue="によると")
    tampered = replace(result, relation_proposals=(proposal,))
    assert validate_language_result(text, tampered).decision == FAIL


def test_dropped_ambiguous_or_reference_fails():
    text = "天気予報によると、明日は雨らしい。"
    result = analyze(text)
    assert result.ambiguous
    tampered = replace(result, ambiguous=())
    assert validate_language_result(text, tampered).decision == FAIL


def _empty_structure(text):
    return HaruStructure(
        source_text=text, claims=(), claims_by_kind={},
        entities=(), references=(), relations=(),
        ambiguity_registry=(), duplicate_groups=())


def test_empty_structure_for_held_text_fails_with_result():
    text = "彼は来るかもしれない。"
    result = analyze(text)
    report = validate_structure(_empty_structure(text), result)
    assert report.decision == FAIL


def test_empty_structure_without_result_or_text_unverified():
    report = validate_structure(
        _empty_structure("彼は来るかもしれない。"))
    assert report.decision == UNVERIFIED


def test_structure_recomputation_with_text_only():
    text = "猫は動物だ。"
    assert validate_structure(
        organize(analyze(text)), text=text).decision == PASS
    assert validate_structure(
        _empty_structure(text), text=text).decision == FAIL


def test_fabricated_entity_fails_structure():
    text = "猫は動物だ。"
    result = analyze(text)
    structure = organize(result)
    fake = Entity(name="犬", roles=("subject",),
                  spans=(SourceSpan(0, 1, "猫"),),
                  evidence_ids=(result.claims[0].evidence_id,))
    tampered = replace(
        structure, entities=structure.entities + (fake,))
    assert validate_structure(tampered, result).decision == FAIL


def test_memory_fake_kind_fails():
    m = HaruMemory()
    record = m.add("猫は動物だ。", source_id="X")
    claim = replace(record.claims[0], kind="fact")
    object.__setattr__(record, "claims", (claim,))
    assert validate_memory(m).decision == FAIL


def test_memory_empty_claims_fails():
    m = HaruMemory()
    record = m.add("猫は動物だ。", source_id="X")
    object.__setattr__(record, "claims", ())
    object.__setattr__(record, "time_words", ())
    assert validate_memory(m).decision == FAIL


def test_memory_time_words_tampering_fails():
    m = HaruMemory()
    record = m.add("扉は昨日開いた。", source_id="X")
    object.__setattr__(record, "time_words", ((),))
    assert validate_memory(m).decision == FAIL


def test_memory_duplicate_state_tampering_fails():
    m = HaruMemory()
    m.add("扉は開いた。", source_id="X")
    dup = m.add("扉は開いた。", source_id="X")
    assert dup.is_duplicate
    object.__setattr__(dup, "duplicate_of", None)
    assert validate_memory(m).decision == FAIL


# -- B. Verification recomputation -------------------------------------------

def test_counterevidence_omission_tamper_fails():
    observations = [obs("扉は開いた。", "X"),
                    obs("扉が開いた。", "Y"),
                    obs("扉は開かなかった。", "Z")]
    verdict = verify("扉は開いた。", observations)
    assert verdict.status == "CONTRADICTS"
    assert verdict.counterevidence_ids
    tampered = replace(verdict, counterevidence_ids=(),
                       status="SUPPORTS", accepted=True)
    assert validate_verification(
        tampered, observations).decision == FAIL


def test_support_and_held_omission_tamper_fails():
    observations = [obs("扉は開いた。", "X"),
                    obs("扉が開いた。", "Y")]
    verdict = verify("扉は開いた。", observations)
    assert verdict.accepted
    tampered = replace(
        verdict,
        supporting_evidence_ids=verdict.supporting_evidence_ids[:1])
    assert validate_verification(
        tampered, observations).decision == FAIL

    held_obs = ["天気予報によると、明日は雨らしい。"]
    held_verdict = verify("明日は雨だ。", held_obs)
    assert held_verdict.held_evidence_ids
    tampered = replace(held_verdict, held_evidence_ids=())
    assert validate_verification(
        tampered, held_obs).decision == FAIL


def test_supports_without_support_fails():
    verdict = verify("扉は開いた。", [obs("猫は動物だ。", "X")])
    tampered = replace(verdict, status="SUPPORTS")
    assert validate_verification(tampered).decision == FAIL
    assert validate_verification(
        tampered, [obs("猫は動物だ。", "X")]).decision == FAIL


def test_multi_claim_hypothesis_verdict_must_be_out_of_model():
    observations = [obs("扉は開いた。", "X"),
                    obs("扉が開いた。", "Y"),
                    obs("猫は動物だ。", "Z")]
    verdict = verify("扉は開いた。猫は動物だ。", observations)
    assert verdict.status == "OUT_OF_MODEL"
    tampered = replace(verdict, status="SUPPORTS", accepted=True)
    assert validate_verification(
        tampered, observations).decision == FAIL
    assert validate_verification(tampered).decision == FAIL


def test_accepted_with_unverified_support_never_passes():
    observations = [obs("扉は開いた。", "X"),
                    obs("扉が開いた。")]
    verdict = verify("扉は開いた。", observations)
    assert not verdict.accepted
    tampered = replace(verdict, accepted=True)
    report = validate_verification(tampered, observations)
    assert report.decision in (FAIL, UNVERIFIED)
    assert report.decision != PASS


# -- C. derived_from root inflation ------------------------------------------

def test_memory_unambiguous_bare_derived_normalizes_to_record_id():
    m = HaruMemory()
    a = m.add("扉は開いた。", source_id="X")
    b = m.add("窓は開いた。", source_id="Y",
              derived_from=(a.evidence_id,))
    assert b.provenance.derived_from == (a.record_id,)
    # A later same-text record must not retroactively add a root.
    m.add("扉は開いた。", source_id="Z")
    rows = {r.record_id: r for r in m.records}
    analysis = record_dependency_roots(m.records)
    assert analysis.root_by_record[b.record_id] == {"source:X"}
    assert rows[b.record_id].provenance.derived_from == (a.record_id,)


def test_memory_ambiguous_bare_derived_is_unverified_placeholder():
    m = HaruMemory()
    a = m.add("扉は開いた。", source_id="X")
    m.add("扉は開いた。", source_id="Z")
    b = m.add("窓は開いた。", source_id="Y",
              derived_from=(a.evidence_id,))
    analysis = record_dependency_roots(m.records)
    roots = analysis.root_by_record[b.record_id]
    assert roots != {"source:X", "source:Z"}  # never expands
    assert len(roots) == 1
    assert b.record_id in analysis.unverified_record_ids
    assert m.stats()["unverified_records"] == 1
    # Later records do not retroactively resolve it either.
    m.add("扉は開いた。", source_id="W")
    analysis = record_dependency_roots(m.records)
    assert analysis.root_by_record[b.record_id] == roots


def test_memory_future_bare_derived_never_gains_roots():
    m = HaruMemory()
    future_text = "扉は開いた。"
    b = m.add("窓は開いた。", source_id="Y",
              derived_from=(whole_id(future_text),))
    before = record_dependency_roots(m.records) \
        .root_by_record[b.record_id]
    assert b.record_id in record_dependency_roots(
        m.records).unverified_record_ids
    m.add(future_text, source_id="X")
    after = record_dependency_roots(m.records) \
        .root_by_record[b.record_id]
    assert after == before
    assert "source:X" not in after


def test_old_checkpoint_ambiguous_derived_placeholder_not_inflation():
    text = "扉は開いた。"
    checkpoint = {
        "format": "haru-memory-v1",
        "records": [
            {"sequence": 0, "evidence_id": whole_id(text),
             "source_text": text, "supersedes": None,
             "duplicate_of": None,
             "provenance": {"source_id": "X", "derived_from": [],
                            "origin_note": None}},
            {"sequence": 1, "evidence_id": whole_id(text),
             "source_text": text, "supersedes": None,
             "duplicate_of": None,
             "provenance": {"source_id": "Z", "derived_from": [],
                            "origin_note": None}},
            {"sequence": 2, "evidence_id": whole_id("窓は開いた。"),
             "source_text": "窓は開いた。", "supersedes": None,
             "duplicate_of": None,
             "provenance": {"source_id": "Y",
                            "derived_from": [whole_id(text)],
                            "origin_note": None}},
        ],
    }
    restored = HaruMemory.restore(checkpoint)
    analysis = record_dependency_roots(restored.records)
    derived = restored.records[2]
    assert len(analysis.root_by_record[derived.record_id]) == 1
    assert derived.record_id in analysis.unverified_record_ids
    # Round-trip from the restored form is exact.
    upgraded = restored.checkpoint()
    assert HaruMemory.restore(
        json.loads(json.dumps(upgraded))).checkpoint() == upgraded


def test_verify_exact_text_republication_accepts():
    text = "扉は開いた。"
    observations = [
        obs(text, "X"),
        obs(text, "Y", derived_from=(whole_id(text),)),
        obs(text, "Z"),
    ]
    verdict = verify(text, observations)
    assert verdict.status == "SUPPORTS"
    assert verdict.support_roots == ("source:X", "source:Z")
    assert verdict.unverified_support_ids == ()
    assert verdict.accepted is True
    assert validate_verification(
        verdict, observations).decision == PASS


def test_verify_unspecified_same_text_does_not_merge():
    text = "扉は開いた。"
    observations = [obs(text, "X"), obs(text),
                    obs("扉が開いた。", "Y")]
    verdict = verify(text, observations)
    assert verdict.accepted is False
    assert verdict.unverified_support_ids
    assert validate_verification(
        verdict, observations).decision != FAIL


def test_verify_ambiguous_derived_not_accepted():
    text = "扉は開いた。"
    observations = [
        obs(text, "X"), obs(text, "Z"),
        obs("扉が開いた。", "Y", derived_from=(whole_id(text),)),
    ]
    verdict = verify(text, observations)
    assert verdict.accepted is False
    assert verdict.unverified_support_ids


# -- D. Cycle memo order dependence / deep chains ----------------------------

def test_dependency_roots_order_invariant_random_graphs():
    rng = random.Random(20261214)
    for _ in range(60):
        n = rng.randint(2, 9)
        ids = [f"N{i}" for i in range(n)]
        nodes = []
        for rid in ids:
            parents = tuple(
                rng.choice(ids + ["ext"])
                for _ in range(rng.randint(0, 2)))
            source = rng.choice([None, "X", "Y", "Z"])
            nodes.append(ProvenanceNode(rid, Provenance(
                source_id=source, derived_from=parents)))
        base = dependency_roots(nodes)
        for _ in range(8):
            shuffled = list(nodes)
            rng.shuffle(shuffled)
            again = dependency_roots(shuffled)
            assert again.roots == base.roots
            assert again.root_by_record == base.root_by_record
            assert again.unverified_record_ids == \
                base.unverified_record_ids


def test_dependency_roots_deep_chain_iterative():
    n = 1600
    nodes = [ProvenanceNode("N0", Provenance(source_id="X"))]
    nodes += [ProvenanceNode(
        f"N{i}", Provenance(derived_from=(f"N{i - 1}",)))
        for i in range(1, n)]
    analysis = dependency_roots(nodes, [f"N{n - 1}"])
    assert analysis.roots == {"source:X"}


def test_cycle_with_external_root_order_invariant():
    nodes = [
        ProvenanceNode("A", Provenance(derived_from=("B", "C"))),
        ProvenanceNode("B", Provenance(derived_from=("A",))),
        ProvenanceNode("C", Provenance(source_id="X")),
    ]
    base = dependency_roots(nodes)
    for perm in (nodes[::-1], [nodes[1], nodes[2], nodes[0]]):
        again = dependency_roots(perm)
        assert again.root_by_record == base.root_by_record
    assert base.unverified_record_ids == ("A", "B")


# -- E. Correction semantics -------------------------------------------------

def test_correcting_superseded_record_refused():
    m = HaruMemory()
    old = m.add("扉は開いた。", source_id="X")
    head = m.add_correction(old.record_id, "扉は開かなかった。",
                            source_id="X")
    before = m.checkpoint()
    with pytest.raises(ValueError, match="superseded"):
        m.add_correction(old.record_id, "扉は閉じた。",
                         source_id="X")
    assert m.checkpoint() == before
    # Correcting the live head still works.
    m.add_correction(head.record_id, "扉は閉じた。", source_id="X")


def test_branching_corrections_second_refused():
    m = HaruMemory()
    old = m.add("扉は開いた。", source_id="X")
    m.add_correction(old.record_id, "扉は開かなかった。",
                     source_id="X")
    with pytest.raises(ValueError):
        m.add_correction(old.record_id, "窓は開いた。",
                         source_id="Y")
    assert m.stats()["superseded"] == 1


def test_correcting_duplicate_record_refused_pointing_at_original():
    m = HaruMemory()
    first = m.add("扉は開いた。", source_id="X")
    dup = m.add("扉は開いた。", source_id="X")
    with pytest.raises(ValueError, match="duplicate"):
        m.add_correction(dup.record_id, "扉は開かなかった。",
                         source_id="X")
    # The original remains correctable.
    m.add_correction(first.record_id, "扉は開かなかった。",
                     source_id="X")


def test_same_text_same_source_correction_refused_no_vanish():
    m = HaruMemory()
    old = m.add("扉は開いた。", source_id="X")
    before = m.checkpoint()
    with pytest.raises(ValueError, match="duplicate|no-op"):
        m.add_correction(old.record_id, "扉は開いた。",
                         source_id="X")
    assert m.checkpoint() == before
    assert m.stats()["live_records"] == 1


def test_same_text_different_source_correction_allowed():
    m = HaruMemory()
    old = m.add("扉は開いた。", source_id="X")
    fixed = m.add_correction(old.record_id, "扉は開いた。",
                             source_id="Y")
    assert not fixed.is_duplicate
    assert m.stats()["live_records"] == 1
    assert validate_memory(m).decision == PASS


def test_readding_superseded_text_revives_as_live_record():
    m = HaruMemory()
    old = m.add("扉は開いた。", source_id="X")
    m.add_correction(old.record_id, "扉は開かなかった。",
                     source_id="X")
    again = m.add("扉は開いた。", source_id="X")
    # Not a duplicate of the superseded record: it is live, and
    # the contradiction with the correction is visible.
    assert not again.is_duplicate
    stats = m.stats()
    assert stats["live_records"] == 2
    assert len(m.contradictions()) == 1
    assert validate_memory(m).decision == PASS
    restored = HaruMemory.restore(
        json.loads(m.checkpoint_json()))
    assert restored.checkpoint() == m.checkpoint()
    assert restored.stats() == m.stats()


def test_correction_back_to_original_text_stays_live():
    m = HaruMemory()
    old = m.add("扉は開いた。", source_id="X")
    head = m.add_correction(old.record_id, "扉は開かなかった。",
                            source_id="X")
    back = m.add_correction(head.record_id, "扉は開いた。",
                            source_id="X")
    assert not back.is_duplicate
    assert m.stats()["live_records"] == 1
    assert m.contradictions() == ()
    assert validate_memory(m).decision == PASS


def test_stats_live_root_counts():
    m = HaruMemory()
    x = m.add("扉は開いた。", source_id="X")
    m.add("扉は開いた。", source_id="Y")
    m.add_correction(x.record_id, "扉は開かなかった。",
                     source_id="X")
    stats = m.stats()
    # All-record fields keep their meaning...
    assert stats["records"] == 3
    assert stats["superseded"] == 1
    assert stats["verified_dependency_roots"] == 2
    # ...and live fields describe the current view.
    assert stats["live_records"] == 2
    assert stats["live_verified_dependency_roots"] == 2
    assert stats["live_dependency_roots"] == 2
    assert stats["live_unverified_records"] == 0


# -- F. Provenance / checkpoint type validation ------------------------------

def test_provenance_source_id_normalization_and_validation():
    assert Provenance(source_id="  X  ").source_id == "X"
    with pytest.raises(ValueError):
        Provenance(source_id="")
    with pytest.raises(ValueError):
        Provenance(source_id="   ")
    with pytest.raises(ValueError):
        Provenance(source_id=123)


def test_provenance_derived_from_validation():
    with pytest.raises(ValueError):
        Provenance(derived_from="ev:abc")  # bare str, not char-split
    with pytest.raises(ValueError):
        Provenance(derived_from=(123,))
    with pytest.raises(ValueError):
        Provenance(derived_from=("",))
    mutable = ["A"]
    prov = Provenance(derived_from=mutable)
    mutable.append("B")
    assert prov.derived_from == ("A",)
    with pytest.raises(ValueError):
        Provenance(origin_note=123)


def test_add_source_id_and_provenance_simultaneous_error():
    m = HaruMemory()
    with pytest.raises(ValueError):
        m.add("扉は開いた。", source_id="X",
              provenance=Provenance(source_id="Y"))
    with pytest.raises(ValueError):
        m.add("扉は開いた。", derived_from=("A",),
              provenance=Provenance(source_id="Y"))
    assert m.stats()["records"] == 0


def _checkpoint_with(mutator):
    m = HaruMemory()
    m.add("扉は開いた。", source_id="X")
    checkpoint = m.checkpoint()
    mutator(checkpoint)
    return checkpoint


@pytest.mark.parametrize("mutator", [
    lambda c: c.update(extra=1),
    lambda c: c["records"][0].update(extra=1),
    lambda c: c["records"][0]["provenance"].update(extra=1),
    lambda c: c["records"][0].pop("source_text"),
    lambda c: c["records"][0].pop("evidence_id"),
    lambda c: c["records"][0].pop("sequence"),
    lambda c: c.pop("records"),
    lambda c: c["records"][0].update(sequence=True),
    lambda c: c["records"][0].update(sequence=0.0),
    lambda c: c["records"][0].update(sequence="0"),
    lambda c: c["records"][0].update(provenance="X"),
    lambda c: c["records"][0].update(provenance=[]),
    lambda c: c["records"][0]["provenance"].update(
        derived_from="ev:abc"),
    lambda c: c["records"][0]["provenance"].update(
        derived_from=[123]),
    lambda c: c["records"][0]["provenance"].update(source_id=123),
    lambda c: c["records"][0]["provenance"].update(source_id=""),
    lambda c: c["records"][0].update(source_text=123),
    lambda c: c["records"][0].update(supersedes=123),
])
def test_checkpoint_restore_strict_types(mutator):
    with pytest.raises(ValueError):
        HaruMemory.restore(_checkpoint_with(mutator))


def test_checkpoint_round_trip_normalized_forms():
    m = HaruMemory()
    a = m.add("扉は開いた。", source_id="  X  ")
    m.add("窓は開いた。", source_id="Y",
          derived_from=[a.evidence_id], origin_note=" note ")
    checkpoint = m.checkpoint()
    assert checkpoint["records"][0]["provenance"]["source_id"] == "X"
    restored = HaruMemory.restore(
        json.loads(m.checkpoint_json()))
    assert restored.checkpoint() == checkpoint
    assert restored.stats() == m.stats()


def test_restore_branching_supersedes_refused():
    m = HaruMemory()
    old = m.add("扉は開いた。", source_id="X")
    m.add_correction(old.record_id, "扉は開かなかった。",
                     source_id="X")
    checkpoint = m.checkpoint()
    branch = copy.deepcopy(checkpoint["records"][1])
    branch["sequence"] = 2
    branch["record_id"] = f"{branch['evidence_id']}#2"
    checkpoint["records"].append(branch)
    with pytest.raises(ValueError):
        HaruMemory.restore(checkpoint)


# -- G. Empty / claimless admission ------------------------------------------

@pytest.mark.parametrize("text", ["", " ", "　", "。", "、", "！？"])
def test_claimless_text_held_not_admitted(text):
    m = HaruMemory()
    with pytest.raises(GateRefusal) as excinfo:
        m.add(text, source_id="X")
    assert excinfo.value.report.decision == HOLD
    assert "no claims" in " ".join(
        c.reason for c in excinfo.value.report.checks)
    assert m.stats()["records"] == 0
    report = admit_to_memory(m, text, source_id="X")
    assert report.decision == HOLD
    assert not report.admitted
    assert m.stats()["records"] == 0


def test_validate_empty_memory_pass_with_honest_counts():
    report = validate_memory(HaruMemory())
    assert report.decision == PASS
    assert report.counts[NA] >= 1
    assert report.counts[PASS] == report.counts["applicable"]


# -- H. Gate robustness --------------------------------------------------------

@pytest.mark.parametrize("field,value", [
    ("confidence", "high"),
    ("confidence", True),
    ("subject", 123),
    ("polarity", "1"),
    ("polarity", True),
    ("cues", "によると"),
    ("time_words", (123,)),
])
def test_malformed_claim_fields_fail_not_raise(field, value):
    text = "猫は動物だ。"
    result = analyze(text)
    claim = replace(result.claims[0], **{field: value})
    report = validate_language_result(
        text, replace(result, claims=(claim,)))
    assert report.decision == FAIL


def test_float_span_fails_not_raise():
    text = "猫は動物だ。"
    result = analyze(text)
    claim = replace(result.claims[0],
                    span=SourceSpan(0.0, 4.0, "猫は動物"))
    report = validate_language_result(
        text, replace(result, claims=(claim,)))
    assert report.decision == FAIL


# -- I. Cue-helper migration ---------------------------------------------------

@pytest.mark.parametrize("text", [
    "太郎は本を買ってきた。",
    "たらこは美味しい。",
    "かもめは飛んだ。",
    "この道は危ない。",
    "扉が開かなかったら、家にいる。",
])
def test_cue_helper_cases_pass_gate(text):
    report = gate_observation(text)
    assert report.decision == PASS, report.to_dict()


def test_tokyo_origin_supports_verdict_passes_gate():
    observations = [obs("太郎は東京から来た。", "X"),
                    obs("太郎が東京から来た。", "Y")]
    verdict = verify("太郎は東京から来た。", observations)
    assert verdict.status == "SUPPORTS"
    assert validate_verification(
        verdict, observations).decision == PASS


def test_reported_negative_and_conditional_polarity_pass():
    # Reported negative content keeps polarity -1; the ambiguous
    # らしい reading holds admission but is not a FAIL.
    report = gate_observation("扉は開かなかったらしい。")
    assert report.decision == HOLD
    assert report.counts[FAIL] == 0
    report = gate_observation("扉は開くかもしれない。")
    assert report.counts[FAIL] == 0


# -- J. texts_processed honesty ------------------------------------------------

def test_texts_processed_counts_admitted_storage_analyses():
    m = HaruMemory()
    m.add("扉は開いた。", source_id="X")
    assert m.stats()["texts_processed"] == 1
    report = admit_to_memory(m, "猫は動物だ。", source_id="Y")
    assert report.admitted
    assert m.stats()["texts_processed"] == 2
    with pytest.raises(GateRefusal):
        m.add("彼は来るかもしれない。")
    assert m.stats()["texts_processed"] == 2
    restored = HaruMemory.restore(
        json.loads(m.checkpoint_json()))
    assert restored.stats()["texts_processed"] == 2


def test_restore_same_text_duplicate_correction_refused():
    # Crafted checkpoint: correction duplicates and supersedes
    # the same record, so the evidence would vanish live.
    m = HaruMemory()
    old = m.add("扉は開いた。", source_id="X")
    m.add("扉は開いた。", source_id="X")  # duplicate
    checkpoint = m.checkpoint()
    checkpoint["records"][1]["supersedes"] = old.record_id
    with pytest.raises(ValueError):
        HaruMemory.restore(checkpoint)


def test_add_self_derivation_by_record_id_refused():
    m = HaruMemory()
    text = "扉は開いた。"
    with pytest.raises(GateRefusal) as excinfo:
        m.add(text, source_id="X",
              derived_from=(f"{whole_id(text)}#0",))
    assert excinfo.value.report.decision == FAIL
    assert m.stats()["records"] == 0


def test_verification_unknown_and_time_mismatch_omission_fails():
    observations = [obs("昨日、扉は開いた。", "X"),
                    obs("あれ。", "Y")]
    verdict = verify("扉は開いた。", observations)
    assert verdict.time_mismatched_evidence_ids
    tampered = replace(verdict, time_mismatched_evidence_ids=(),
                       held_evidence_ids=())
    assert validate_verification(
        tampered, observations).decision == FAIL
    if verdict.unknown_evidence_ids:
        tampered = replace(verdict, unknown_evidence_ids=())
        assert validate_verification(
            tampered, observations).decision == FAIL


def test_verification_malformed_inputs_fail_not_raise():
    verdict = verify("扉は開いた。", [obs("扉は開いた。", "X")])
    assert validate_verification(
        verdict, [123]).decision == FAIL
    tampered = replace(verdict, supporting_evidence_ids="ev:x")
    assert validate_verification(tampered).decision == FAIL
    tampered = replace(verdict, independent_support_count="2")
    assert validate_verification(tampered).decision == FAIL


def test_clean_structure_without_result_is_unverified_not_pass():
    text = "猫は動物だ。"
    report = validate_structure(organize(analyze(text)))
    assert report.decision == UNVERIFIED
