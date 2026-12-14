"""HARU claim <-> relation-graph adapter tests.

Contract under test (docs/haru-graph-adapter.md): only
asserted claims from gate-PASS observations become graph
facts; reported / conditional / uncertain / negated / held
material is retained as annotated non-facts, never dropped
and never upgraded; no causal edge is ever created;
provenance survives adapter-side and round-trips for facts;
duplicate evidence ids are deduplicated with the repeat
occurrence retained.
"""

from __future__ import annotations

import json

import pytest

from fire_ocean.graph import RelationGraph, Triple
from fire_ocean.haru_gate import PASS
from fire_ocean.haru_graph_adapter import (
    CAUSAL_RELATIONS,
    HaruGraphAdapter,
    adapt_claim,
    adapt_claims,
    adapt_memory_record,
    adapt_observation,
    native_triple_to_claim_dict,
)
from fire_ocean.haru_language import analyze
from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_provenance import Provenance
from fire_ocean.haru_types import AssertedClaim, SourceSpan


def _manual_asserted(subject="猫", predicate="である", obj="動物",
                     evidence_id="ev:manual000000001"):
    text = f"{subject}は{obj}{predicate}。"
    return AssertedClaim(
        span=SourceSpan(0, len(text), text),
        evidence_id=evidence_id,
        subject=subject, predicate=predicate, object=obj)


# --- asserted PASS -> fact -------------------------------------------

def test_asserted_gate_pass_becomes_graph_fact():
    adapter = HaruGraphAdapter()
    result = adapter.ingest_observation("猫は動物である。")
    assert result.gate_decision == PASS
    assert len(result.facts) == 1
    assert result.annotated == ()
    fact = result.facts[0]
    assert fact.is_fact
    assert (fact.subject, fact.predicate, fact.object) == (
        "猫", "である", "動物")
    assert fact.modality == "asserted" and fact.polarity == 1
    native = fact.to_native_triple()
    assert native == Triple("猫", "である", "動物",
                            inferred=False, confidence=1.0)
    assert len(adapter.graph) == 1
    assert ("猫", "である", "動物") in adapter.graph
    assert adapter.graph.backward_paths(
        "動物").causal_claim is False


def test_asserted_in_non_pass_observation_is_not_a_fact():
    # Hearsay makes the observation gate-HOLD (ambiguous held
    # material); the plainly asserted second claim must not
    # ride along into the graph.
    adapter = HaruGraphAdapter()
    result = adapter.ingest_observation(
        "猫は動物であるらしい。犬は動物である。")
    assert result.gate_decision == "HOLD"
    assert result.facts == ()
    assert len(adapter.graph) == 0
    by_subject = {a.subject: a for a in result.annotated}
    assert by_subject["犬"].kind == "asserted"
    assert by_subject["犬"].reason == \
        "asserted_but_gate_hold_not_pass"
    assert result.accounted_claims == 2


def test_asserted_claim_with_caller_gate_fail_is_annotated():
    item = adapt_claim(_manual_asserted(), gate_decision="FAIL")
    assert not item.is_fact
    assert item.reason == "asserted_but_gate_fail_not_pass"
    assert item.to_native_triple() is None


def test_invalid_gate_decision_rejected():
    with pytest.raises(ValueError):
        adapt_claim(_manual_asserted(), gate_decision="MAYBE")


def test_incomplete_asserted_pass_is_annotated_not_invented():
    # 雨が降った。 has subject/predicate but no object split;
    # the adapter must not invent an object to force a triple.
    result = adapt_observation("雨が降った。")
    assert result.gate_decision == PASS
    assert result.facts == ()
    assert len(result.annotated) == 1
    item = result.annotated[0]
    assert item.kind == "asserted"
    assert item.reason == "incomplete_triple_missing_object"
    assert item.subject == "雨" and item.object is None
    assert result.accounted_claims == 1


def test_native_triple_rejection_is_annotated_not_raised():
    claim = _manual_asserted(subject="猫\n犬")
    item = adapt_claim(claim, gate_decision=PASS)
    assert not item.is_fact
    assert item.reason.startswith("native_triple_rejected")


# --- non-asserted kinds -> annotated non-facts ------------------------

def test_hearsay_reported_is_annotated_non_fact():
    adapter = HaruGraphAdapter()
    result = adapter.ingest_observation("猫は動物であるらしい。")
    assert result.facts == ()
    assert len(adapter.graph) == 0
    assert len(result.annotated) == 1
    item = result.annotated[0]
    assert item.kind == "reported"
    assert item.modality == "reported"
    assert item.reason == "reported_hearsay_not_asserted"
    assert item.to_native_triple() is None
    # Held/ambiguous material is reported, not dropped.
    assert len(result.ambiguous_evidence_ids) == 1


def test_reported_source_hint_preserved_separately_from_source():
    result = adapt_observation(
        "ニュースによると、猫は動物であるそうだ。",
        provenance=Provenance(source_id="wire-1"))
    item = result.annotated[0]
    assert item.kind == "reported"
    assert item.source_hint == "ニュース"
    assert item.source_id == "wire-1"
    assert result.facts == ()


def test_conditional_gate_pass_still_not_a_fact():
    adapter = HaruGraphAdapter()
    result = adapter.ingest_observation(
        "雨が降れば、試合は中止である。")
    assert result.gate_decision == PASS
    assert result.facts == ()
    assert len(adapter.graph) == 0
    item = result.annotated[0]
    assert item.kind == "conditional"
    assert item.modality == "conditional"
    assert item.condition == "雨が降れば"
    assert item.consequent == "試合は中止である"
    assert item.reason == "conditional_not_asserted"


def test_wish_uncertain_is_annotated_non_fact():
    result = adapt_observation("猫がほしい。")
    assert result.gate_decision == PASS
    assert result.facts == ()
    item = result.annotated[0]
    assert item.kind == "uncertain"
    assert item.modality == "uncertain"
    assert item.claim_reason == "wish"


def test_speculation_uncertain_is_annotated_non_fact():
    result = adapt_observation("猫は動物かもしれない。")
    assert result.facts == ()
    item = result.annotated[0]
    assert item.kind == "uncertain"
    assert item.claim_reason == "modality"


def test_negated_is_explicit_never_flipped_positive():
    adapter = HaruGraphAdapter()
    result = adapter.ingest_observation("猫は動物ではない。")
    assert result.gate_decision == PASS
    assert result.facts == ()
    assert len(adapter.graph) == 0
    item = result.annotated[0]
    assert item.kind == "negated"
    assert item.polarity == -1
    assert item.reason == \
        "negated_polarity_-1_never_flipped_to_positive"
    assert item.to_native_triple() is None
    # No positive 猫/動物 edge exists anywhere in the graph.
    assert adapter.graph.objects("猫", "である") == []


# --- no causal edges ---------------------------------------------------

def test_causal_text_creates_no_causal_edge():
    adapter = HaruGraphAdapter()
    result = adapter.ingest_observation(
        "雨が降ったため、試合は中止になった。")
    assert result.gate_decision == PASS
    assert len(adapter.graph) == 0
    assert not (adapter.graph.relations & CAUSAL_RELATIONS)
    assert "cause_refused" not in adapter.graph.relations
    refused = [p for p in result.proposals
               if p.relation == "cause_refused"]
    assert len(refused) == 1
    assert refused[0].executed is False
    assert refused[0].causal_claim is False
    assert "never_a_causal_edge" in refused[0].reason
    # Both asserted claims are retained annotated (incomplete
    # splits), not dropped and not linked by a cause edge.
    assert result.accounted_claims == 2
    assert all(not a.is_fact for a in result.annotated)


def test_causal_predicate_asserted_pass_is_refused():
    claim = _manual_asserted(subject="雨", predicate="causes",
                             obj="中止")
    item = adapt_claim(claim, gate_decision=PASS)
    assert not item.is_fact
    assert item.reason == "causal_relation_refused_never_an_edge"
    assert item.to_native_triple() is None


def test_non_causal_proposals_not_executed_either():
    result = adapt_observation("雨が降れば、試合は中止である。")
    assert [p.relation for p in result.proposals] == [
        "under_condition"]
    assert result.proposals[0].executed is False


# --- provenance + round-trip ------------------------------------------

def test_provenance_preserved_on_fact():
    prov = Provenance(source_id="src-x",
                      derived_from=("ev:parent00000001#0",),
                      origin_note="field note")
    result = adapt_observation(
        "昨日、猫は動物である。", provenance=prov,
        record_id="ev:wholetext000001#3")
    fact = result.facts[0]
    assert fact.source_id == "src-x"
    assert fact.derived_from == ("ev:parent00000001#0",)
    assert fact.origin_note == "field note"
    assert fact.record_id == "ev:wholetext000001#3"
    assert fact.record_evidence_id is not None
    assert fact.record_evidence_id.startswith("ev:")
    assert fact.evidence_id != fact.record_evidence_id
    assert fact.span_text == "昨日、猫は動物である"
    assert fact.time_words == ("昨日",)
    data = fact.to_claim_dict()
    assert data["provenance"]["source_id"] == "src-x"
    assert data["provenance_status"] == "preserved_adapter_side"
    assert data["causal_claim"] is False
    json.dumps(result.to_dict())  # fully JSON-serializable


def test_round_trip_asserted_fact_preserves_identity():
    adapter = HaruGraphAdapter()
    result = adapter.ingest_observation(
        "猫は動物である。",
        provenance=Provenance(source_id="src-x"),
        record_id="ev:wholetext000001#0")
    fact = result.facts[0]
    native = fact.to_native_triple()
    # Forward then reverse through the adapter lookup.
    data = adapter.claim_dict_for(native)
    assert data["subject"] == fact.subject == "猫"
    assert data["predicate"] == fact.predicate == "である"
    assert data["object"] == fact.object == "動物"
    assert data["evidence_id"] == fact.evidence_id
    assert data["record_id"] == "ev:wholetext000001#0"
    assert data["provenance"]["source_id"] == "src-x"
    assert data["modality"] == "asserted"
    assert data["is_fact"] is True
    # Same via the module-level reverse with annotated record.
    direct = native_triple_to_claim_dict(native, fact)
    assert direct["evidence_id"] == fact.evidence_id


def test_bare_native_triple_reverse_invents_no_provenance():
    data = native_triple_to_claim_dict(
        Triple("猫", "である", "動物"))
    assert data["subject"] == "猫"
    assert data["predicate"] == "である"
    assert data["object"] == "動物"
    assert data["evidence_id"] is None
    assert data["modality"] is None
    assert data["kind"] is None
    assert data["provenance"]["source_id"] is None
    assert data["provenance_status"] == "unavailable_lossy_native"
    assert data["causal_claim"] is False


def test_reverse_mismatched_annotated_rejected():
    fact = adapt_observation("猫は動物である。").facts[0]
    with pytest.raises(ValueError):
        native_triple_to_claim_dict(
            Triple("犬", "である", "動物"), fact)


def test_same_triple_different_evidence_keeps_both_records():
    adapter = HaruGraphAdapter()
    adapter.ingest_observation(
        "猫は動物である。",
        provenance=Provenance(source_id="src-x"))
    adapter.ingest_observation(
        "昨日、猫は動物である。",
        provenance=Provenance(source_id="src-y"))
    # One native edge, two provenance records.
    assert len(adapter.graph) == 1
    assert len(adapter.facts) == 2
    dicts = adapter.claim_dicts_for(
        Triple("猫", "である", "動物"))
    assert len(dicts) == 2
    assert {d["provenance"]["source_id"] for d in dicts} == {
        "src-x", "src-y"}
    assert len({d["evidence_id"] for d in dicts}) == 2
    assert adapter.claim_dict_for(
        Triple("猫", "である", "動物")
    )["provenance_record_count"] == 2


# --- duplicate evidence dedup ------------------------------------------

def test_duplicate_evidence_dedup_by_evidence_id():
    adapter = HaruGraphAdapter()
    first = adapter.ingest_observation(
        "猫は動物である。",
        provenance=Provenance(source_id="src-x"),
        record_id="ev:wholetext000001#0")
    second = adapter.ingest_observation(
        "猫は動物である。",
        provenance=Provenance(source_id="src-y"),
        record_id="ev:wholetext000001#1")
    assert len(first.facts) == 1
    # Same claim evidence id: not re-admitted, even from a
    # different declared source -- but the repeat occurrence
    # is retained with its own provenance, never dropped.
    assert second.facts == ()
    assert len(second.duplicates) == 1
    dup = second.duplicates[0]
    assert dup.status == "duplicate_excluded"
    assert dup.evidence_id == first.facts[0].evidence_id
    assert dup.source_id == "src-y"
    assert dup.record_id == "ev:wholetext000001#1"
    assert dup.to_native_triple() is None
    # Graph holds one edge and one native observation.
    assert len(adapter.graph) == 1
    assert len(adapter.graph.observations) == 1
    assert len(adapter.facts) == 1
    assert len(adapter.duplicates) == 1


def test_dedup_within_one_batch():
    claims = analyze("猫は動物である。").claims
    result = adapt_claims([*claims, *claims],
                          gate_decision=PASS)
    assert len(result.facts) == 1
    assert len(result.duplicates) == 1
    assert result.accounted_claims == 2


# --- memory-record integration -----------------------------------------

def test_memory_record_fact_carries_record_identity():
    memory = HaruMemory()
    record = memory.add("猫は動物である。", source_id="src-x")
    adapter = HaruGraphAdapter()
    result = adapter.ingest_record(record)
    assert result.gate_decision == PASS
    assert len(result.facts) == 1
    fact = result.facts[0]
    assert fact.record_id == record.record_id
    assert fact.record_evidence_id == record.evidence_id
    assert fact.source_id == "src-x"
    assert len(adapter.graph) == 1


def test_duplicate_memory_record_yields_no_fact():
    memory = HaruMemory()
    memory.add("猫は動物である。", source_id="src-x")
    dup_record = memory.add("猫は動物である。",
                            source_id="src-x")
    assert dup_record.duplicate_of is not None
    result = adapt_memory_record(dup_record)
    assert result.facts == ()
    assert len(result.annotated) == 1
    assert result.annotated[0].reason == \
        "duplicate_memory_record_not_independent_evidence"


# --- accounting invariant ----------------------------------------------

def test_every_claim_accounted_for_mixed_observation():
    text = "猫は動物である。犬は動物ではない。鳥がほしい。"
    result = adapt_observation(text)
    total = len(analyze(text).claims)
    assert result.accounted_claims == total
    kinds = {a.kind for a in result.annotated}
    assert kinds == {"negated", "uncertain"}
    assert len(result.facts) == 1


def test_add_facts_to_only_adds_facts():
    graph = RelationGraph()
    result = adapt_observation(
        "猫は動物である。犬は動物ではない。")
    assert result.add_facts_to(graph) == 1
    assert len(graph) == 1
    assert ("猫", "である", "動物") in graph
