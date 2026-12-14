"""HARU layer 7 knowledge integration + stage-5 backward reasoning.

Invented sentences only.  Checks gated admission with
structured refusals, partial-failure batches, held claims
stored but never support, root-based independence,
contradiction / quarantine / stale views, and backward
explanation statuses with missing-premise analysis.
"""

import json

import pytest

from fire_ocean.haru_backward import (
    CONTESTED,
    CONTRADICTED,
    INSUFFICIENT,
    OUT_OF_MODEL,
    SUPPORTED,
    UNIDENTIFIED,
    explain,
    explain_from_knowledge,
)
from fire_ocean.haru_knowledge import IngestItem, KnowledgeBase
from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_provenance import Observation, Provenance

READ = "田中は本を読んだ。"
NOT_READ = "田中は本を読まなかった。"
HEARSAY = "田中は本を読んだと聞いた。"        # reported, gate PASS
UNCERTAIN = "田中は本を読むかもしれない。"    # uncertain, gate PASS
CONDITIONAL = "雨が降れば田中は家にいる。"    # conditional, gate PASS
AMBIGUOUS_HEARSAY = "田中は本を読んだらしい。"  # gate HOLD


def obs(text, source):
    return Observation(text=text, provenance=Provenance(source_id=source))


def assert_jsonable(value):
    json.dumps(value, ensure_ascii=False)


# -- admission -------------------------------------------------------------

def test_ingest_admits_through_gate_with_structured_result():
    kb = KnowledgeBase()
    result = kb.ingest(READ, source_id="X")
    assert result.admitted is True
    assert result.gate_decision == "PASS"
    assert result.record_id.endswith("#0")
    assert result.claim_kinds == ("asserted",)
    assert result.held_claim_count == 0
    assert_jsonable(result.to_dict())


def test_ingest_refusal_is_structured_and_memory_unchanged():
    kb = KnowledgeBase()
    kb.ingest(READ, source_id="X")
    refused = kb.ingest("", source_id="Y")
    assert refused.admitted is False
    assert refused.gate_decision == "HOLD"
    assert any("no claims" in r for r in refused.refusal_reasons)
    assert kb.stats()["records"] == 1
    # Ambiguous hearsay is refused by the gate; layer 7 does
    # not work around the refusal to store it as held.
    held_refused = kb.ingest(AMBIGUOUS_HEARSAY, source_id="Y")
    assert held_refused.admitted is False
    assert held_refused.gate_decision == "HOLD"
    assert kb.stats()["records"] == 1


def test_ingest_invalid_provenance_is_structured_not_raised():
    kb = KnowledgeBase()
    bad_source = kb.ingest(READ, source_id="  ")
    assert bad_source.admitted is False
    assert bad_source.gate_decision == "INVALID"
    # A bare-string derived_from is rejected, never char-split.
    bad_derived = kb.ingest(READ, source_id="X", derived_from="ev:x#0")
    assert bad_derived.admitted is False
    assert bad_derived.gate_decision == "INVALID"
    assert kb.stats()["records"] == 0


def test_ingest_many_partial_failure_no_rollback():
    kb = KnowledgeBase()
    results = kb.ingest_many([
        {"text": READ, "source_id": "X"},
        {"text": "", "source_id": "Y"},               # gate HOLD
        IngestItem(text="佐藤は本を読んだ。", source_id="Z"),
        {"text": READ, "source_id": "W", "bogus": 1},  # INVALID
        "鈴木は本を読んだ。",                          # unspecified
    ])
    assert [r.admitted for r in results] == \
        [True, False, True, False, True]
    assert [r.gate_decision for r in results] == \
        ["PASS", "HOLD", "PASS", "INVALID", "PASS"]
    # Admitted items before and after the failures stay.
    assert kb.stats()["records"] == 3
    assert_jsonable([r.to_dict() for r in results])


def test_ingest_many_later_item_can_derive_from_earlier():
    kb = KnowledgeBase()
    first = kb.ingest(READ, source_id="X")
    results = kb.ingest_many([
        {"text": "田中は新聞を読んだ。", "source_id": "Y",
         "derived_from": (first.record_id,)},
    ])
    assert results[0].admitted is True
    summary = {s["source_id"]: s for s in kb.source_summary()}
    # Derivation inherits the origin root, not Y's own name.
    assert summary["Y"]["roots"] == ["source:X"]
    assert summary["Y"]["verified_roots"] == ["source:X"]


def test_duplicate_ingest_flagged_and_not_live():
    kb = KnowledgeBase()
    kb.ingest(READ, source_id="X")
    dup = kb.ingest(READ, source_id="X")
    assert dup.admitted is True and dup.duplicate is True
    assert len(kb.live_claims()) == 1
    assert kb.stats()["duplicates"] == 1


# -- held claims -------------------------------------------------------------

def test_held_claims_stored_visible_never_support():
    kb = KnowledgeBase()
    for text, source in [(HEARSAY, "H"), (UNCERTAIN, "U"),
                         (CONDITIONAL, "C")]:
        result = kb.ingest(text, source_id=source)
        assert result.admitted is True, result
        assert result.held_claim_count == 1
    held = kb.held_claims()
    assert {h["claim"]["kind"] for h in held} == \
        {"reported", "uncertain", "conditional"}
    assert all(h["held"] is True for h in held)
    assert all(h["support_eligible"] is False for h in held)
    # Held claims are in the live view, flagged -- not dropped.
    assert len(kb.live_claims()) == 3
    # Independence counts them on neither side.
    report = kb.independence_report("田中")
    assert report["groups"] == []
    assert len(report["held_claims"]) == 2  # conditional: subject 雨
    assert_jsonable(report)


def test_held_only_knowledge_is_insufficient_not_supported():
    kb = KnowledgeBase()
    kb.ingest(HEARSAY, source_id="H")
    kb.ingest(UNCERTAIN, source_id="U")
    result = explain_from_knowledge(kb, READ)
    assert result.confidence_status == INSUFFICIENT
    assert result.supporting_evidence == ()
    assert result.held_evidence != ()
    assert any("direct asserted/negated observation" in d
               for d in result.unresolved_dependencies)


# -- independence / dedup roots ---------------------------------------------

def test_multi_source_same_text_counts_each_root_once():
    kb = KnowledgeBase()
    kb.ingest(READ, source_id="X")
    kb.ingest(READ, source_id="Y")
    kb.ingest(READ, source_id="X")  # duplicate, not a third root
    report = kb.independence_report("田中")
    assert len(report["groups"]) == 1
    group = report["groups"][0]
    assert group["support_verified_roots"] == ["source:X", "source:Y"]
    assert group["support_verified_root_count"] == 2
    assert group["counter_verified_root_count"] == 0
    assert group["contradicted"] is False


def test_derived_republication_does_not_add_root():
    kb = KnowledgeBase()
    origin = kb.ingest(READ, source_id="X")
    kb.ingest(READ, source_id="Y",
              derived_from=(origin.record_id,))
    group = kb.independence_report("田中")["groups"][0]
    assert group["support_verified_roots"] == ["source:X"]
    assert len(group["support_record_ids"]) == 2


def test_unspecified_source_counts_zero_verified_roots():
    kb = KnowledgeBase()
    kb.ingest(READ)  # no source declared
    group = kb.independence_report("田中")["groups"][0]
    assert group["support_verified_root_count"] == 0
    assert len(group["support_unverified_record_ids"]) == 1
    summary = kb.source_summary()
    assert summary[-1]["source_id"] is None
    assert summary[-1]["verified_roots"] == []


def test_independence_groups_separate_contents():
    kb = KnowledgeBase()
    kb.ingest(READ, source_id="X")
    kb.ingest("田中は新聞を読んだ。", source_id="X")
    kb.ingest(NOT_READ, source_id="Y")
    report = kb.independence_report("田中")
    by_object = {g["object"]: g for g in report["groups"]}
    assert set(by_object) == {"本", "新聞"}
    assert by_object["本"]["support_verified_root_count"] == 1
    assert by_object["本"]["counter_verified_roots"] == ["source:Y"]
    assert by_object["本"]["contradicted"] is True
    assert by_object["新聞"]["counter_verified_root_count"] == 0


def test_source_summary_counts_and_roots():
    kb = KnowledgeBase()
    kb.ingest(READ, source_id="X")
    kb.ingest("佐藤は本を読んだ。", source_id="X")
    kb.ingest(UNCERTAIN, source_id="U")
    kb.ingest("鈴木は本を読んだ。")
    summary = {s["source_id"]: s for s in kb.source_summary()}
    assert summary["X"]["records"] == 2
    assert summary["X"]["live_records"] == 2
    assert summary["X"]["direct_claims"] == 2
    assert summary["X"]["verified_roots"] == ["source:X"]
    assert summary["U"]["held_claims"] == 1
    assert summary[None]["unverified_record_ids"] != []
    assert_jsonable(kb.source_summary())


# -- contradictions / quarantine / stale -------------------------------------

def test_contradiction_surfacing_with_record_ids():
    kb = KnowledgeBase()
    pos = kb.ingest(READ, source_id="X")
    neg = kb.ingest(NOT_READ, source_id="Y")
    contradictions = kb.contradictions()
    assert len(contradictions) == 1
    entry = contradictions[0]
    assert entry["subject"] == "田中"
    assert entry["status"] == "AMBIGUOUS_HELD"
    assert entry["resolved"] is False
    assert entry["positive_record_ids"] == [pos.record_id]
    assert entry["negative_record_ids"] == [neg.record_id]
    assert_jsonable(contradictions)


def test_quarantine_reasons():
    kb = KnowledgeBase()
    kb.ingest(READ, source_id="X")          # contradicted subject
    kb.ingest(NOT_READ, source_id="Y")      # contradicted subject
    kb.ingest("佐藤は本を読んだ。")          # unspecified source
    kb.ingest(UNCERTAIN, source_id="U")     # held (subject 田中)
    kb.ingest("鈴木は本を読んだ。", source_id="Z")  # clean
    quarantine = {q["source_id"]: q for q in kb.quarantine()}
    assert "contradicted_subject" in quarantine["X"]["reasons"]
    assert "contradicted_subject" in quarantine["Y"]["reasons"]
    assert quarantine[None]["reasons"] == ["unspecified_source"]
    assert "held_claims" in quarantine["U"]["reasons"]
    assert "Z" not in quarantine
    assert_jsonable(kb.quarantine())


def test_stale_superseded_and_cutoff_sequence_based():
    kb = KnowledgeBase()
    old = kb.ingest(READ, source_id="X")
    kb.ingest("佐藤は本を読んだ。", source_id="Y")
    correction = kb.correct(old.record_id, "田中は雑誌を読んだ。",
                            source_id="X")
    assert correction.admitted is True
    assert correction.supersedes == old.record_id

    stale = kb.stale()
    assert [s["record_id"] for s in stale] == [old.record_id]
    assert stale[0]["reasons"] == ["superseded"]
    assert stale[0]["superseded_by"] == correction.record_id
    assert stale[0]["sequence_age"] == 2
    # The superseded claim leaves the live view; history stays.
    assert all(c["record_id"] != old.record_id
               for c in kb.live_claims())
    assert kb.stats()["records"] == 3

    older = kb.stale(cutoff_sequence=2)
    assert {s["sequence"] for s in older} == {0, 1}
    assert any("older_than_cutoff" in s["reasons"] for s in older)
    with pytest.raises(ValueError):
        kb.stale(cutoff_sequence=-1)
    with pytest.raises(ValueError):
        kb.stale(cutoff_sequence=True)
    assert_jsonable(older)


def test_correct_unknown_target_is_invalid_result():
    kb = KnowledgeBase()
    result = kb.correct("ev:0000000000000000#0", READ, source_id="X")
    assert result.admitted is False
    assert result.gate_decision == "INVALID"
    assert kb.stats()["records"] == 0


def test_checkpoint_restore_round_trip_through_knowledge_base():
    kb = KnowledgeBase()
    kb.ingest(READ, source_id="X")
    kb.ingest(UNCERTAIN, source_id="U")
    restored = KnowledgeBase.restore(
        json.loads(json.dumps(kb.checkpoint())))
    assert restored.checkpoint() == kb.checkpoint()
    assert len(restored.held_claims()) == 1


def test_views_are_json_serializable():
    kb = KnowledgeBase()
    kb.ingest(READ, source_id="X")
    kb.ingest(NOT_READ, source_id="Y")
    kb.ingest(HEARSAY, source_id="H")
    for view in (kb.live_claims(), kb.held_claims(),
                 kb.contradictions(), kb.quarantine(),
                 kb.stale(cutoff_sequence=1), kb.source_summary(),
                 kb.independence_report("田中"), kb.stats()):
        assert_jsonable(view)


# -- backward reasoning --------------------------------------------------------

def test_backward_supported_two_independent_roots():
    result = explain(READ, [obs(READ, "X"), obs(READ, "Y")])
    assert result.confidence_status == SUPPORTED
    assert result.accepted is True
    assert result.unresolved_dependencies == ()
    assert result.missing_premises == ()
    assert result.supporting_evidence != ()
    assert result.counterevidence == ()
    assert result.support_roots == ("source:X", "source:Y")
    assert result.independent_support_count == 2
    assert len(result.premises) == 3
    assert result.derivation_path != ()
    assert result.verification_status == "UNVERIFIED"
    assert result.causal_claim is False
    assert_jsonable(result.to_dict())


def test_backward_same_source_never_double_counted():
    result = explain(READ, [obs(READ, "X"), obs(READ, "X"),
                            obs(READ, "X")])
    assert result.confidence_status == INSUFFICIENT
    assert result.independent_support_count == 1
    assert result.support_roots == ("source:X",)
    assert any("second verified independent" in d
               for d in result.unresolved_dependencies)


def test_backward_derived_republication_not_second_root():
    origin = obs(READ, "X")
    from fire_ocean.haru_types import evidence_id_for
    origin_id = evidence_id_for(READ, 0, len(READ))
    republication = Observation(
        text=READ,
        provenance=Provenance(source_id="Y",
                              derived_from=(origin_id,)))
    result = explain(READ, [origin, republication])
    assert result.confidence_status == INSUFFICIENT
    assert result.independent_support_count == 1


def test_backward_unverified_provenance_abstains():
    result = explain(READ, [READ, READ])  # unspecified provenance
    assert result.confidence_status == INSUFFICIENT
    assert result.independent_support_count == 0
    assert any("specified provenance" in d
               for d in result.unresolved_dependencies)


def test_backward_contested_support_and_counter():
    result = explain(READ, [obs(READ, "X"), obs(READ, "Y"),
                            obs(NOT_READ, "Z")])
    assert result.confidence_status == CONTESTED
    assert result.accepted is False
    assert result.supporting_evidence != ()
    assert result.counterevidence != ()
    assert result.counter_roots == ("source:Z",)
    assert any("counterevidence" in d
               for d in result.unresolved_dependencies)
    # Derivation path records the counterevidence search.
    assert any("counterevidence search: found" in step
               for step in result.derivation_path)


def test_backward_contradicted_counter_only():
    result = explain(READ, [obs(NOT_READ, "Z")])
    assert result.confidence_status == CONTRADICTED
    assert result.supporting_evidence == ()
    assert result.counterevidence != ()


def test_backward_insufficient_no_evidence_names_missing():
    result = explain(READ, [obs("佐藤は本を読んだ。", "X")])
    assert result.confidence_status == INSUFFICIENT
    assert result.supporting_evidence == ()
    joined = " ".join(result.unresolved_dependencies)
    assert "direct asserted/negated observation" in joined
    assert "second verified independent" in joined
    assert result.premises != ()


def test_backward_held_only_evidence_insufficient():
    result = explain(READ, [obs(HEARSAY, "H"), obs(UNCERTAIN, "U")])
    assert result.confidence_status == INSUFFICIENT
    assert result.supporting_evidence == ()
    assert result.held_evidence != ()
    assert any("held evidence is never upgraded" in d
               for d in result.unresolved_dependencies)


def test_backward_causal_conclusion_out_of_model():
    result = explain("雨が降ったので田中は家にいた。",
                     [obs("田中は家にいた。", "X")])
    assert result.confidence_status == OUT_OF_MODEL
    assert result.causal_claim is False
    assert result.accepted is False
    assert any("causation is out of model" in d
               for d in result.unresolved_dependencies)


def test_backward_multi_claim_out_of_model_nothing_dropped():
    result = explain("田中は本を読んだ。佐藤は新聞を読んだ。",
                     [obs(READ, "X"), obs(READ, "Y")])
    assert result.confidence_status == OUT_OF_MODEL
    joined = " ".join(result.unresolved_dependencies)
    assert "田中は本を読んだ" in joined
    assert "佐藤は新聞を読んだ" in joined
    assert "explain separately" in joined


def test_backward_held_conclusion_out_of_model():
    result = explain(HEARSAY, [obs(READ, "X"), obs(READ, "Y")])
    assert result.confidence_status == OUT_OF_MODEL
    assert any("conclusion itself is held" in d
               for d in result.unresolved_dependencies)


def test_backward_unidentified_subject():
    result = explain("彼は本を読んだ。", [obs(READ, "X")])
    assert result.confidence_status == UNIDENTIFIED
    assert any("subject" in d
               for d in result.unresolved_dependencies)


def test_backward_no_numeric_probability_anywhere():
    result = explain(READ, [obs(READ, "X")])
    data = result.to_dict()
    assert "probability" not in json.dumps(data)
    assert isinstance(data["confidence_status"], str)
    assert_jsonable(data)


def test_backward_gate_validation_status():
    plain = explain(READ, [obs(READ, "X"), obs(READ, "Y")])
    assert plain.verification_status == "UNVERIFIED"
    validated = explain(READ, [obs(READ, "X"), obs(READ, "Y")],
                        validate_with_gate=True)
    assert validated.verification_status == "PASS"
    assert validated.confidence_status == SUPPORTED
    # Gate PASS is contract consistency, not model scope:
    # a causal conclusion stays OUT_OF_MODEL.
    causal = explain("雨が降ったので田中は家にいた。", [],
                     validate_with_gate=True)
    assert causal.confidence_status == OUT_OF_MODEL


def test_backward_derivation_path_ordered_and_complete():
    result = explain(READ, [obs(READ, "X")])
    path = result.derivation_path
    assert path[0].startswith("conclusion:")
    assert any(step.startswith("verify:") for step in path)
    assert any("counterevidence search" in step for step in path)
    assert any("independence:" in step for step in path)
    assert "abstaining as INSUFFICIENT" in path[-1]


def test_explain_from_knowledge_uses_live_view_only():
    kb = KnowledgeBase()
    first = kb.ingest(READ, source_id="X")
    kb.ingest(READ, source_id="Y")
    assert explain_from_knowledge(kb, READ).confidence_status \
        == SUPPORTED
    # Correcting one support away removes it from evidence:
    # one root remains, so the explanation abstains.
    kb.correct(first.record_id, "田中は雑誌を読んだ。",
               source_id="X")
    result = explain_from_knowledge(kb, READ)
    assert result.confidence_status == INSUFFICIENT
    assert result.independent_support_count == 1


def test_explain_from_bare_memory():
    memory = HaruMemory()
    memory.add(READ, source_id="X")
    memory.add(READ, source_id="Y")
    result = explain_from_knowledge(memory, READ)
    assert result.confidence_status == SUPPORTED
    with pytest.raises(ValueError):
        explain_from_knowledge(object(), READ)


def test_explain_rejects_non_string_conclusion():
    with pytest.raises(ValueError):
        explain(None, [])
