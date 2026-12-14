"""HARU context/reasoning layers (layer 3, new 2026-12-14).

Invented sentences only.  Checks order invariance,
contradiction rules, and hypothesis-verification traps:
negation never flipped, hearsay/conditional/speculation
never upgraded, temporal order never causal.
"""

import itertools
import json

from fire_ocean.haru_context import integrate
from fire_ocean.haru_provenance import Observation, Provenance
from fire_ocean.haru_reason import (
    CONTRADICTS,
    INSUFFICIENT_EVIDENCE,
    OUT_OF_MODEL,
    SUPPORTS,
    UNIDENTIFIED,
    verify,
)

TEXTS = ["扉は開いた。", "猫が庭にいた。", "扉は開かなかった。",
         "天気予報によると、明日は雨だ。"]


def test_order_invariance_permutations():
    base = integrate(TEXTS)
    for perm in itertools.permutations(TEXTS):
        ctx = integrate(list(perm))
        assert set(ctx.entity_names) == set(base.entity_names)
        assert ctx.claim_multiset() == base.claim_multiset()
        assert [c.to_dict() for c in ctx.contradictions] == \
            [c.to_dict() for c in base.contradictions]
        assert ctx.to_dict() == base.to_dict()


def test_same_time_contradiction_held():
    ctx = integrate(["扉は開いた。", "扉は開かなかった。"])
    assert len(ctx.contradictions) == 1
    c = ctx.contradictions[0]
    assert c.subject == "扉" and c.resolved is False
    assert c.status == "AMBIGUOUS_HELD"
    assert c.positive_evidence_ids and c.negative_evidence_ids


def test_different_time_no_contradiction():
    ctx = integrate(["昨日、扉は開いた。", "今日、扉は開かなかった。"])
    assert ctx.contradictions == ()


def test_hearsay_conditional_uncertain_never_contradict():
    ctx = integrate([
        "扉は開いた。",
        "扉は開かなかったらしい。",       # reported
        "扉が開かなかったら、困る。",     # conditional-ish
        "扉は開かないかもしれない。",     # uncertain
    ])
    assert ctx.contradictions == ()
    assert ctx.held_claims()


def test_verify_supports_single_not_accepted():
    # Plain string = unspecified provenance: independence is
    # unverified and counts zero, never assumed independent.
    v = verify("扉は開いた。", ["扉は開いた。"])
    assert v.status == SUPPORTS
    assert v.accepted is False
    assert v.independent_support_count == 0
    assert v.unverified_support_ids
    assert v.causal_claim is False


def test_verify_duplicate_observations_not_independent():
    obs = [Observation("扉は開いた。", Provenance(source_id="X")),
           Observation("扉は開いた。", Provenance(source_id="X"))]
    v = verify("扉は開いた。", obs)
    assert v.status == SUPPORTS
    assert v.independent_support_count == 1
    assert v.accepted is False


def test_verify_two_independent_supports_accepted():
    # Two distinct texts are not enough: distinct sources are.
    # Distinct untimed texts: a timed observation (朝、...)
    # must not support an untimed hypothesis.
    obs = [Observation("扉は開いた。", Provenance(source_id="X")),
           Observation("扉が開いた。", Provenance(source_id="Y"))]
    v = verify("扉は開いた。", obs)
    assert v.status == SUPPORTS
    assert v.independent_support_count == 2
    assert v.accepted is True


def test_verify_negation_never_flipped():
    v = verify("扉は開いた。", ["扉は開かなかった。"])
    assert v.status == CONTRADICTS
    assert v.counterevidence_ids
    # And a negative hypothesis is supported by negation.
    v2 = verify("扉は開かなかった。", ["扉は開かなかった。"])
    assert v2.status == SUPPORTS


def test_verify_counterevidence_blocks_acceptance():
    v = verify("扉は開いた。",
               ["扉は開いた。", "朝、扉は開いた。",
                "扉は開かなかった。"])
    assert v.status == CONTRADICTS
    assert v.accepted is False


def test_verify_hearsay_not_upgraded():
    v = verify("明日は雨だ。",
               ["天気予報によると、明日は雨だ。"])
    assert v.status == INSUFFICIENT_EVIDENCE
    assert v.held_evidence_ids
    assert v.accepted is False


def test_verify_conditional_not_upgraded():
    v = verify("扉は開いた。", ["扉が開いたら、猫が入る。"])
    assert v.status == INSUFFICIENT_EVIDENCE
    assert v.accepted is False


def test_verify_speculation_not_upgraded():
    v = verify("扉は開いた。", ["扉は開くかもしれない。"])
    assert v.status == INSUFFICIENT_EVIDENCE
    assert v.accepted is False


def test_verify_temporal_is_not_causal():
    v = verify("雨が降ったから家にいた。",
               ["雨が降った。だから家にいた。"])
    assert v.status == OUT_OF_MODEL
    assert v.causal_claim is False
    assert v.accepted is False


def test_verify_unidentified_subject():
    v = verify("それは大きかった。", ["猫が庭にいた。"])
    assert v.status == UNIDENTIFIED


def test_verify_no_evidence_insufficient():
    v = verify("扉は開いた。", ["猫が庭にいた。"])
    assert v.status == INSUFFICIENT_EVIDENCE
    assert v.supporting_evidence_ids == ()


def test_verdict_json_serializable():
    v = verify("扉は開いた。", TEXTS)
    json.dumps(v.to_dict(), ensure_ascii=False)
    json.dumps(integrate(TEXTS).to_dict(), ensure_ascii=False)
