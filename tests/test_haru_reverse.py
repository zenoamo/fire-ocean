"""Reverse model + web-search escalation tests."""

from fire_ocean.haru_reverse import (
    ReverseEscalator, SearchResult, fixture_search,
    reverse_claim)
from fire_ocean.haru_zero_weight import run_audit
from pathlib import Path


def test_reverse_deterministic_and_modalities():
    a = reverse_claim("東京は日本の首都だとの噂だ。")
    b = reverse_claim("東京は日本の首都だとの噂だ。")
    assert a.to_dict() == b.to_dict()
    modalities = {c.modality for c in a.candidates}
    assert {"asserted", "reported", "conditional",
            "uncertain"} <= modalities
    assert any(c.role == "refute" for c in a.candidates)
    assert a.refutation_conditions


def test_missing_info_and_queries():
    pronoun = reverse_claim("彼は来た。")
    assert "subject_identity" in {m.kind for m in pronoun.missing}
    hearsay = reverse_claim("東京は日本の首都だとの噂だ。")
    assert "source" in {m.kind for m in hearsay.missing}
    assert all(q for q in hearsay.queries)


def _fixtures():
    return {"東京": [
        SearchResult("東京", "東京は日本の首都である。",
                     "https://ja.wikipedia.org/wiki/東京"),
        SearchResult("首都", "日本の首都は東京である。",
                     "https://www.japan.go.jp/x"),
    ]}


def test_hearsay_resolves_via_independent_roots():
    esc = ReverseEscalator(fixture_search(_fixtures()))
    out = esc.resolve("東京は日本の首都だとの噂だ。")
    assert out.outcome == "resolved_admit"
    assert out.independent_roots >= 2
    # Original hearsay sentence itself never admitted.
    assert "東京は日本の首都だとの噂だ。" not in \
        out.admitted_sentences
    assert esc.memory.records  # supporting sentences admitted


def test_search_results_cannot_bypass_gate():
    # Only hearsay snippets on the web: gate must refuse them,
    # so resolution cannot happen.
    fixtures = {"東京": [
        SearchResult("噂", "東京は日本の首都だとの噂だ。",
                     "https://a.example.jp/1"),
        SearchResult("噂2", "東京は日本の首都だとの噂だ。",
                     "https://b.example.jp/2"),
    ]}
    esc = ReverseEscalator(fixture_search(fixtures))
    out = esc.resolve("東京は日本の首都だとの噂だ。")
    assert out.outcome == "still_hold"
    assert out.admitted_sentences == ()


def test_same_domain_is_one_root():
    fixtures = {"東京": [
        SearchResult("東京", "東京は日本の首都である。",
                     "https://a.example.jp/1"),
        SearchResult("首都", "日本の首都は東京である。",
                     "https://a.example.jp/2"),
    ]}
    esc = ReverseEscalator(fixture_search(fixtures))
    out = esc.resolve("東京は日本の首都だとの噂だ。")
    assert out.independent_roots == 1
    assert out.outcome == "still_hold"


def test_budget_enforcement():
    calls = []

    def search(query):
        calls.append(query)
        return [SearchResult("x", "彼は来た。",
                             "https://a.example.jp/")] * 50

    esc = ReverseEscalator(search, max_queries=2,
                           max_results=3)
    out = esc.resolve("彼は来た。")
    assert out.queries_used <= 2
    assert out.results_seen <= 3
    assert len(calls) <= 2


def test_pronoun_still_holds_without_identity():
    fixtures = {"彼": [
        SearchResult("日記", "彼は来た。彼は会議に出席した。",
                     "https://blog.example.jp/d")]}
    esc = ReverseEscalator(fixture_search(fixtures))
    out = esc.resolve("彼は来た。")
    assert out.outcome == "still_hold"


def test_zero_weight_audit_still_passes():
    audit = run_audit(Path(__file__).resolve().parents[1])
    assert audit.learned_parameters == 0
    assert audit.ok, audit.summary()
