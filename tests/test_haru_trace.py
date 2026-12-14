"""Tests for HARU audit-agent tracing (Sentry-ready, local sink)."""

import json

from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_trace import (
    SCENARIOS,
    Tracer,
    estimate_tokens,
    run_audit_agent,
    run_demo,
)


def test_span_tree_structure():
    tracer = run_demo(Tracer(dsn=""))
    assert len(tracer.roots) == 3
    for root in tracer.roots:
        assert root.op == "gen_ai.invoke_agent"
        ops = [c.op for c in root.children]
        assert ops[0] == "gen_ai.chat"
        assert all(op == "gen_ai.execute_tool" for op in ops[1:])
        assert all(c.parent_id == root.span_id
                   for c in root.children)
        assert root.duration_ms >= 0
    # JSON round-trip
    data = json.loads(tracer.to_json())
    assert len(data) == 3
    model_attrs = data[0]["children"][0]["attributes"]
    assert model_attrs["haru.tokens_estimated"] is True
    assert model_attrs["gen_ai.request.model"] == "haru-language"
    assert model_attrs["gen_ai.response.model"] == "haru-language"
    assert model_attrs["gen_ai.usage.input_tokens"] > 0
    assert model_attrs["gen_ai.usage.output_tokens"] > 0
    assert model_attrs["gen_ai.usage.total_tokens"] == (
        model_attrs["gen_ai.usage.input_tokens"]
        + model_attrs["gen_ai.usage.output_tokens"])


def test_scenario_outcomes():
    memory = HaruMemory()
    tracer = Tracer(dsn="")
    results = {
        scenario: run_audit_agent(
            tracer, scenario, text, memory,
            hypothesis=hypothesis)
        for scenario, text, hypothesis in SCENARIOS
    }
    clean = results["clean-fact"]
    assert clean.gate_decision == "PASS"
    assert clean.independent_decision == "PASS"
    assert clean.admitted is True

    hearsay = results["hearsay-false-pass"]
    # The false PASS: without the independent checker the gate
    # would PASS an asserted hearsay claim.
    assert hearsay.claim_kinds == ("asserted",)
    assert hearsay.gate_without_independent == "PASS"
    assert hearsay.independent_decision == "FAIL"
    assert hearsay.gate_decision == "FAIL"
    assert hearsay.admitted is False

    held = results["held-modality"]
    assert held.gate_decision == "HOLD"
    assert held.admitted is False

    # Only the clean fact entered memory.
    assert memory.stats()["records"] == 1


def test_dsn_absent_fallback(monkeypatch):
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    tracer = Tracer()
    assert tracer.dsn is None
    assert tracer.sentry_active is False
    run_demo(tracer)
    assert len(tracer.roots) == 3


def test_bad_dsn_falls_back_to_local():
    # sentry-sdk may be absent or reject the DSN; either way the
    # local sink must keep working and never raise.
    tracer = Tracer(dsn="not-a-valid-dsn")
    run_demo(tracer)
    assert len(tracer.roots) == 3
    assert "haru-audit-agent:clean-fact" in tracer.render_tree()


def test_no_source_text_on_spans():
    tracer = run_demo(Tracer(dsn=""))
    blob = tracer.to_json()
    for _scenario, text, _hyp in SCENARIOS:
        assert text not in blob


def test_estimate_tokens_labelled_and_monotonic():
    assert estimate_tokens("") == 0
    assert estimate_tokens("猫") == 1
    assert estimate_tokens("あ" * 100) > estimate_tokens("あ" * 10)


def test_before_mode_admits_false_pass_legacy_only():
    from fire_ocean.haru_trace import run_extended

    memory = HaruMemory()
    legacy: list = []
    tracer = Tracer(dsn="")
    results = {
        r.scenario: r
        for r in run_extended(tracer, mode="before")}
    hearsay = results["hearsay-false-pass"]
    assert hearsay.independent_decision == "NOT_RUN"
    assert hearsay.gate_decision == "PASS"
    assert hearsay.admitted is True
    assert hearsay.outcome == "fact"  # the bug, reproduced
    # No independent-checker span in before traces.
    for root in tracer.roots:
        assert all(c.name != "independent checker"
                   for c in root.children)
        assert root.attributes["haru.mode"] == "before"
    # Legacy admission never touched HaruMemory.
    assert memory.stats()["records"] == 0


def test_extended_fixed_outcomes():
    from fire_ocean.haru_trace import (
        EXTENDED_SCENARIOS, run_extended)

    results = run_extended(Tracer(dsn=""), mode="fixed")
    for result, (_name, _text, expected) in zip(
            results, EXTENDED_SCENARIOS):
        assert result.outcome == expected, result.scenario


def test_conversation_grouping_and_correction():
    from fire_ocean.haru_trace import run_conversation

    tracer = Tracer(dsn="")
    conv = run_conversation(
        tracer, mode="fixed", conversation_id="conv-test")
    assert conv["corrected"] is True
    assert conv["memory_stats"]["records"] == 3
    assert conv["memory_stats"]["superseded"] == 1
    assert conv["memory_stats"]["live_records"] == 2
    assert len(tracer.roots) == 3
    for root in tracer.roots:
        assert root.attributes[
            "gen_ai.conversation.id"] == "conv-test"
    # Turn 2 verification: one observation passed to verify(),
    # so acceptance needs a second root it does not have.
    assert conv["turns"][1].verdict_status is not None


def test_benchmark_before_vs_fixed():
    from fire_ocean.haru_trace import benchmark

    before = benchmark(runs=3, mode="before")
    fixed = benchmark(runs=3, mode="fixed")
    assert before["false_fact_admissions"] == 3
    assert fixed["false_fact_admissions"] == 0
    assert fixed["outcome_accuracy"] == 1.0
    assert before["outcome_accuracy"] < 1.0
    assert fixed["checker_share"] > 0
    assert fixed["duplicate_recompute_share"] > 0.5
