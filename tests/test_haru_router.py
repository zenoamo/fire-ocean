"""Tests for tiered HARU -> LLM -> human router."""

from fire_ocean.haru_router import (
    LLMDecision, StubLLM, TieredRouter)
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
