"""Tests for tiered HARU -> LLM -> human router."""

from fire_ocean.haru_router import (
    REASON_CODES, LLMDecision, RouteDecision, StubLLM,
    TieredRouter, derive_reason_code)
from fire_ocean.haru_trace import Tracer


def make_router(**kw):
    return TieredRouter(llm=StubLLM(), tracer=Tracer(dsn=""), **kw)


def test_pass_fast_path_no_llm():
    stub = StubLLM()
    r = TieredRouter(llm=stub, tracer=Tracer(dsn=""))
    d = r.route("猫は動物だ。")
    assert (d.tier, d.outcome) == ("haru", "admit")
    assert stub.calls == 0


def test_fail_fast_path_block():
    r = make_router()
    d = r.route("明日は雨だとの噂だ。")
    assert (d.tier, d.outcome) == ("haru", "block")


def test_hold_escalates_to_llm():
    r = make_router()
    d = r.route("彼は「明日行く」と言った。")
    assert d.tier == "llm" and d.llm is not None
    assert d.llm.simulated is True


def test_low_confidence_goes_human():
    r = make_router()
    d = r.route("彼の心は氷だ。")
    assert (d.tier, d.outcome) == ("human", "queued")
    assert len(r.review_queue) == 1
    item = r.resolve_review(d.review_item_id, "held")
    assert item.resolved == "held"


def test_llm_asserted_disagreement_goes_human():
    def assertive(text, ctx):
        return LLMDecision("admit", "asserted", 0.95, 10, 5, 1.0)
    r = TieredRouter(llm=assertive, tracer=Tracer(dsn=""))
    d = r.route("彼は犯人ではない。")
    assert d.tier == "human"


def test_budget_exhaustion_queues():
    r = make_router(max_escalations=1)
    r.route("彼は犯人ではない。")
    d = r.route("彼は「明日行く」と言った。")
    assert d.tier == "human"
    assert r.metrics.budget_rejections == 1


def test_circuit_breaker_opens_after_failures():
    r = TieredRouter(llm=StubLLM(fail=True), tracer=Tracer(dsn=""),
                     breaker_failure_threshold=2)
    r.route("彼は犯人ではない。")
    r.route("彼は「明日行く」と言った。")
    assert r.breaker_open
    d = r.route("彼の心は氷だ。")
    assert d.tier == "human" and "circuit breaker" in d.reason


def test_metrics_summary():
    r = make_router()
    for text in ("猫は動物だ。", "明日は雨だとの噂だ。",
                 "彼は犯人ではない。"):
        r.route(text)
    s = r.metrics.summary()
    assert s["total"] == 3
    assert s["fast_path_coverage"] == round(2 / 3, 4)
    assert s["escalation_rate"] == round(1 / 3, 4)
    assert s["latency_saved_vs_always_llm"] > 0.5


def test_reason_codes_distinguish_hold_causes():
    # Content-first priority: an accompanying pronoun does
    # not mask opinion / conditional / metaphor / hearsay /
    # speculation; pronoun_unresolved is for plain claims
    # whose only held material is the unresolved reference.
    cases = (
        ("彼は幸運だった。", "opinion_held"),
        ("彼が来たら、会議を始める。", "conditional"),
        ("彼の心は氷だ。", "metaphor_suspect"),
        ("彼は学生だ。", "pronoun_unresolved"),
        ("新製品が出るらしい。", "hearsay_reported"),
        ("彼女は来るかもしれない。", "speculation"),
        ("東京の天気", "fragment"),
    )
    r = make_router()
    for text, expected in cases:
        d = r.route(text)
        assert d.haru_gate == "HOLD", text
        assert d.reason_code == expected, text
        assert d.reason_code in REASON_CODES
        assert expected in d.reason
    summary = r.metrics.summary()
    assert summary["escalation_by_reason"] == {
        code: 1 for _text, code in cases}
    # Human queue items carry the same code.
    assert {item.reason_code for item in r.review_queue} == set(
        summary["human_by_reason"])


def test_reason_code_none_on_fast_path():
    r = make_router()
    # PASS fact, PASS stored-nonfact opinion/metaphor, and
    # FAIL hearsay all decide at tier 1: no abstention code.
    for text in ("猫は動物だ。", "この端末は優れた端末だ。",
                 "時間は金だ。", "明日は雨だとの噂だ。"):
        d = r.route(text)
        assert d.tier == "haru", text
        assert d.reason_code == "none", text
    assert r.metrics.summary()["escalation_by_reason"] == {}


def test_derive_reason_code_other_and_priority():
    assert derive_reason_code(("negated",)) == "other"
    assert derive_reason_code(
        ("uncertain",), ("figurative",)) == "metaphor_suspect"
    # Opinion outranks conditional/metaphor/pronoun.
    assert derive_reason_code(
        ("conditional", "uncertain"), ("", "opinion"),
        unresolved_reference_count=1) == "opinion_held"
    # Fragment outranks a bare pronoun.
    assert derive_reason_code(
        ("unknown", "asserted"), ("unparseable", ""),
        unresolved_reference_count=1,
        unknown_count=1) == "fragment"


def test_route_decision_reason_code_backward_compat():
    # Old positional/keyword constructions without the new
    # field still work and default to the fast-path code.
    d = RouteDecision(
        tier="haru", outcome="admit", haru_gate="PASS",
        claim_kinds=("asserted",), latency_ms=1.0,
        haru_latency_ms=1.0, reason="old construction")
    assert d.reason_code == "none"
