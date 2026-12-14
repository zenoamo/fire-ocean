"""HARU structure layer (layer 2, new implementation 2026-12-14).

Invented sentences only; checks organization contracts, not
Japanese understanding.
"""

import json

from fire_ocean.haru_language import analyze
from fire_ocean.haru_structure import organize, predicate_core


def test_claims_grouped_by_kind():
    s = organize(analyze("扉は開いた。窓は閉まらなかった。"))
    assert len(s.claims_by_kind["asserted"]) == 1
    assert len(s.claims_by_kind["negated"]) == 1


def test_entities_with_provenance():
    s = organize(analyze("猫は動物だ。"))
    names = {e.name: e for e in s.entities}
    assert "猫" in names and "動物" in names
    assert names["猫"].roles == ("subject",)
    assert names["動物"].roles == ("object",)
    assert names["猫"].evidence_ids
    assert names["猫"].spans[0].text == "猫は動物だ"


def test_reference_candidates_never_resolved():
    s = organize(analyze("猫が庭にいた。それは大きかった。"))
    assert len(s.references) == 1
    ref = s.references[0]
    assert ref.candidates == ("猫",)      # one candidate...
    assert ref.to_dict()["resolved"] is False  # ...not a resolution


def test_reference_without_candidates_stays_unresolved():
    s = organize(analyze("あれは扉だ。"))
    assert s.references[0].candidates == ()
    assert s.references[0].to_dict()["resolved"] is False


def test_relations_carried_through_proposed():
    s = organize(analyze("雨が降った。だから家にいた。"))
    assert [r.relation for r in s.relations] == ["cause_refused"]
    assert s.relations[0].status == "PROPOSED"
    assert s.relations[0].executed is False


def test_ambiguity_registry_holds_everything():
    s = organize(analyze("猫が庭にいた。それは大きかった。"
                          "明日は雨らしい。"))
    kinds = [a.kind for a in s.ambiguity_registry]
    assert "unresolved_reference" in kinds
    assert "ambiguous_interpretation" in kinds
    assert all(a.resolved is False for a in s.ambiguity_registry)


def test_duplicate_grouping_not_independent():
    s = organize(analyze("扉は開いた。扉は開いた。"))
    assert len(s.duplicate_groups) == 1
    group = s.duplicate_groups[0]
    assert len(group.evidence_ids) == 2       # all retained
    assert group.independent_count == 1       # not independent


def test_opposite_polarity_not_duplicate():
    s = organize(analyze("扉は開いた。扉は開かなかった。"))
    assert s.duplicate_groups == ()


def test_predicate_core_shared_across_polarity():
    pos = analyze("扉は開いた。").claims[0]
    neg = analyze("扉は開かなかった。").claims[0]
    assert predicate_core(pos) == predicate_core(neg) == "開"
    nominal_pos = analyze("猫は動物だ。").claims[0]
    nominal_neg = analyze("猫は動物ではない。").claims[0]
    assert predicate_core(nominal_pos) == \
        predicate_core(nominal_neg) == "動物"


def test_structure_json_serializable_and_deterministic():
    text = "猫が庭にいた。それは大きかった。雨が降ったら、家にいる。"
    a = organize(analyze(text)).to_dict()
    b = organize(analyze(text)).to_dict()
    assert a == b
    json.dumps(a, ensure_ascii=False)
