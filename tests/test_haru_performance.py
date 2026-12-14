"""HARU performance hardening (Task 6): equivalence, not just speed.

Invented sentences only.  The pre-optimization algorithms are
kept here as reference implementations and the optimized code
must match them exactly on every corpus, including
contradictions and time separation.  Speed is asserted via
operation counts (how many times ``analyze`` /
``record_dependency_roots`` run), not wall-clock thresholds,
so these tests cannot flake on a loaded machine.  Measured
timings live in ``docs/performance/HARDENING_BENCHMARK.md``
and ``examples/haru_perf_benchmark.py``.
"""

import itertools
import random

import pytest

import fire_ocean.haru_context as haru_context
import fire_ocean.haru_ops as haru_ops
from fire_ocean.haru_context import (
    IntegratedClaim,
    check_order_invariance,
    clear_context_caches,
    context_cache_info,
    context_signature,
    detect_contradictions,
    integrate,
    sampled_permutations,
)
from fire_ocean.haru_language import analyze
from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_ops import integrity_check
from fire_ocean.haru_structure import (
    claim_object_key,
    effective_time_words,
    normalized_claim_key,
    organize,
    predicate_core,
)
from fire_ocean.haru_types import (
    AssertedClaim,
    NegatedClaim,
    ReportedClaim,
    SourceSpan,
)


@pytest.fixture(autouse=True)
def _clean_caches():
    clear_context_caches()
    yield
    clear_context_caches()


# -- reference (pre-optimization) implementations ---------------------------

def reference_detect_contradictions(integrated):
    """Pairwise original: pos x neg scan per key."""
    positives, negatives = {}, {}
    for ic in integrated:
        claim = ic.claim
        if claim.subject is None or predicate_core(claim) is None:
            continue
        key = (claim.subject, predicate_core(claim),
               claim_object_key(claim))
        if claim.kind == "asserted" and claim.polarity > 0:
            positives.setdefault(key, []).append(ic)
        elif claim.kind == "negated" and claim.polarity < 0:
            negatives.setdefault(key, []).append(ic)
    out = []
    for key in sorted(set(positives) & set(negatives),
                      key=lambda k: (str(k[0]), str(k[1]),
                                     str(k[2]))):
        pos, neg = positives[key], negatives[key]
        bad_pos, bad_neg, shared = set(), set(), set()
        for p in pos:
            for n in neg:
                if p.time_words and n.time_words and \
                        set(p.time_words).isdisjoint(n.time_words):
                    continue
                bad_pos.add(p.claim.evidence_id)
                bad_neg.add(n.claim.evidence_id)
                shared |= set(p.time_words) & set(n.time_words)
        if not bad_pos:
            continue
        out.append((key, tuple(sorted(bad_pos)),
                    tuple(sorted(bad_neg)),
                    tuple(sorted(shared))))
    return out


def contradiction_tuples(contradictions):
    return [((c.subject, c.content, c.object),
             c.positive_evidence_ids, c.negative_evidence_ids,
             c.time_words) for c in contradictions]


def reference_integrate_dict(texts):
    """Original integrate(): re-analyze every text, list scans."""
    integrated, entity_names = [], []
    for text in texts:
        result = analyze(text)
        structure = organize(result)
        for entity in structure.entities:
            if entity.name not in entity_names:
                entity_names.append(entity.name)
        for claim in result.claims:
            integrated.append(IntegratedClaim(
                claim=claim, source_text=text,
                time_words=effective_time_words(result, claim)))
    from fire_ocean.haru_context import HaruContext
    ctx = HaruContext(
        structures=(), integrated_claims=tuple(integrated),
        entity_names=tuple(entity_names), contradictions=())
    data = ctx.to_dict()
    data["contradictions"] = [
        {"subject": key[0], "content": key[1], "object": key[2],
         "positive_evidence_ids": list(pos),
         "negative_evidence_ids": list(neg),
         "time_words": list(times),
         "status": "AMBIGUOUS_HELD", "resolved": False}
        for key, pos, neg, times in
        reference_detect_contradictions(tuple(integrated))]
    return data


CORPORA = [
    ["扉は開いた。", "猫が庭にいた。", "扉は開かなかった。"],
    ["昨日、扉は開いた。", "今日、扉は開かなかった。"],
    ["朝、扉は開いた。", "朝、扉は開かなかった。",
     "夜、扉は開かなかった。", "扉は開いた。"],
    ["猫は動物だ。", "猫は動物ではない。", "犬は動物だ。"],
    ["彼は本を読んだ。", "彼は新聞を読まなかった。",
     "彼は本を読まなかった。"],
    ["扉は開いた。", "扉は開いた。", "扉は開かなかったらしい。",
     "天気予報によると、明日は雨だ。"],
    [f"猫{i}が庭にいた。" for i in range(20)]
    + ["扉は開いた。", "扉は開かなかった。"],
    [],
    ["扉は開いた。"],
]


@pytest.mark.parametrize("texts", CORPORA)
def test_integrate_matches_reference(texts):
    assert integrate(texts).to_dict() == \
        reference_integrate_dict(texts)
    # Second call is cache-hot; result must not drift.
    assert integrate(texts).to_dict() == \
        reference_integrate_dict(texts)


@pytest.mark.parametrize("texts", CORPORA)
def test_claim_multiset_matches_normalized_key(texts):
    from collections import Counter
    ctx = integrate(texts)
    assert ctx.claim_multiset() == Counter(
        normalized_claim_key(ic.claim)
        for ic in ctx.integrated_claims)


def _claim(kind, subject, predicate, obj, evidence_id):
    cls = {"asserted": AssertedClaim, "negated": NegatedClaim,
           "reported": ReportedClaim}[kind]
    return cls(
        span=SourceSpan(0, 1, "x"), evidence_id=evidence_id,
        subject=subject, predicate=predicate, object=obj)


def test_detect_contradictions_matches_pairwise_reference_fuzz():
    rng = random.Random(20261214)
    subjects = ["扉", "猫", None, "彼"]
    predicates = ["開いた", "開かなかった", "読んだ",
                  "読まなかった", "動物だ", "動物ではない", None]
    objects = [None, "本", "新聞", "動物"]
    times = [(), ("朝",), ("夜",), ("朝", "夜"), ("昨日",)]
    kinds = ["asserted", "negated", "reported"]
    for trial in range(300):
        integrated = tuple(
            IntegratedClaim(
                claim=_claim(rng.choice(kinds),
                             rng.choice(subjects),
                             rng.choice(predicates),
                             rng.choice(objects),
                             f"ev:{trial}-{i}"),
                source_text="x",
                time_words=rng.choice(times))
            for i in range(rng.randrange(0, 14)))
        assert contradiction_tuples(
            detect_contradictions(integrated)) == \
            reference_detect_contradictions(integrated)


def test_detect_contradictions_large_same_key_is_not_pairwise():
    # 400 positives x 400 negatives under one key: the old
    # pairwise scan did 160k pair checks; equivalence on the
    # aggregate form is what matters here (no timing assert).
    integrated = tuple(
        [IntegratedClaim(
            claim=_claim("asserted", "扉", "開いた", None,
                         f"ev:p{i}"),
            source_text="x",
            time_words=("朝",) if i % 2 else ())
         for i in range(400)]
        + [IntegratedClaim(
            claim=_claim("negated", "扉", "開かなかった", None,
                         f"ev:n{i}"),
            source_text="x",
            time_words=("夜",) if i % 2 else ("朝",))
           for i in range(400)])
    assert contradiction_tuples(
        detect_contradictions(integrated)) == \
        reference_detect_contradictions(integrated)


# -- caching: operation counts, isolation -----------------------------------

def test_permutation_reintegration_analyzes_each_text_once(
        monkeypatch):
    calls = []
    real_analyze = haru_context.analyze

    def counting(text):
        calls.append(text)
        return real_analyze(text)

    monkeypatch.setattr(haru_context, "analyze", counting)
    texts = [f"猫{i}が庭にいた。" for i in range(50)]
    report = check_order_invariance(texts)
    assert report.ok and report.permutations_checked == 12
    # Base integration + 12 permutations, but each distinct
    # text is analyzed exactly once.
    assert len(calls) == 50
    assert sorted(calls) == sorted(texts)


def test_repeated_text_in_one_integrate_analyzed_once(monkeypatch):
    calls = []
    real_analyze = haru_context.analyze
    monkeypatch.setattr(
        haru_context, "analyze",
        lambda text: (calls.append(text), real_analyze(text))[1])
    ctx = integrate(["扉は開いた。"] * 5 + ["扉は開かなかった。"])
    assert len(calls) == 2
    assert len(ctx.structures) == 6
    assert len(ctx.contradictions) == 1


def test_cached_structure_mutation_does_not_poison_cache():
    first = integrate(["扉は開いた。"])
    first.structures[0].claims_by_kind.clear()
    first.structures[0].claims_by_kind["asserted"] = ()
    second = integrate(["扉は開いた。"])
    assert second.structures[0] is not first.structures[0]
    assert second.structures[0].claims_by_kind["asserted"]
    assert second.to_dict() == reference_integrate_dict(
        ["扉は開いた。"])


def test_clear_context_caches():
    integrate(["扉は開いた。", "猫が庭にいた。"])
    info = context_cache_info()
    assert info["text_contribution"]["currsize"] == 2
    clear_context_caches()
    info = context_cache_info()
    assert info["text_contribution"]["currsize"] == 0
    assert info["content_key"]["currsize"] == 0


# -- permutation coverage ----------------------------------------------------

def test_sampled_permutations_exhaustive_up_to_four():
    texts = ["a。", "b。", "c。"]
    perms = sampled_permutations(texts)
    assert set(perms) == set(itertools.permutations(texts))
    assert len(perms) == 6
    # Duplicate texts collapse to distinct orderings.
    assert len(sampled_permutations(["x。", "x。", "y。"])) == 3


def test_sampled_permutations_capped_and_deterministic_above_four():
    texts = [f"猫{i}が庭にいた。" for i in range(50)]
    perms = sampled_permutations(texts)
    assert len(perms) == 12  # hard cap, not O(n) rotations
    assert len(set(perms)) == 12
    assert perms[0] == tuple(texts)
    assert perms[1] == tuple(reversed(texts))
    assert perms[2] == tuple(sorted(texts))
    assert perms[3] == tuple(sorted(texts, reverse=True))
    # Deterministic for a fixed seed; seed actually matters.
    assert sampled_permutations(texts) == perms
    assert sampled_permutations(texts, seed=1) != perms
    assert len(sampled_permutations(texts, max_permutations=5)) == 5
    with pytest.raises(ValueError):
        sampled_permutations(texts, max_permutations=0)


def test_check_order_invariance_report_and_contradictions():
    texts = ["扉は開いた。", "猫が庭にいた。",
             "扉は開かなかった。", "犬が庭にいた。"]
    report = check_order_invariance(texts)
    assert report.ok and report.exhaustive
    assert report.permutations_checked == 24
    assert report.to_dict()["ok"] is True

    many = [f"猫{i}が庭にいた。" for i in range(30)] + \
        ["扉は開いた。", "扉は開かなかった。"]
    report = check_order_invariance(many)
    assert report.ok and not report.exhaustive
    assert report.permutations_checked == 12
    # Signature really is order-invariant on this corpus,
    # contradictions included.
    base = context_signature(integrate(many))
    assert context_signature(
        integrate(list(reversed(many)))) == base
    assert integrate(many).contradictions


# -- integrity_check: exact-equivalence operation counts ---------------------

def _memory_with_history():
    memory = HaruMemory()
    memory.add("扉は開いた。", source_id="bench-a")
    memory.add("扉は開いた。", source_id="bench-a")  # duplicate
    memory.add("猫が庭にいた。", source_id="bench-b",
               derived_from=())
    return memory


def test_integrity_check_ok_and_roots_computed_once(monkeypatch):
    calls = []
    real = haru_ops.record_dependency_roots

    def counting(records, *args, **kwargs):
        calls.append(len(tuple(records)))
        return real(records, *args, **kwargs)

    monkeypatch.setattr(
        haru_ops, "record_dependency_roots", counting)
    report = integrity_check(_memory_with_history())
    assert report["ok"] is True
    assert report["checkpoint_round_trip_equal"] is True
    assert report["roots_consistent"] is True
    assert report["records"] == 3
    # Round-trip exact => restored roots are provably the
    # original analysis; only one roots computation in ops.
    assert calls == [3]


def test_integrity_check_recomputes_roots_when_round_trip_differs(
        monkeypatch):
    memory = _memory_with_history()
    other = HaruMemory()
    other.add("犬が庭にいた。", source_id="bench-c")
    monkeypatch.setattr(
        HaruMemory, "restore",
        classmethod(lambda cls, checkpoint: other))
    calls = []
    real = haru_ops.record_dependency_roots

    def counting(records, *args, **kwargs):
        records = tuple(records)
        calls.append(len(records))
        return real(records, *args, **kwargs)

    monkeypatch.setattr(
        haru_ops, "record_dependency_roots", counting)
    report = integrity_check(memory)
    assert report["ok"] is False
    assert report["checkpoint_round_trip_equal"] is False
    assert any("round-trip" in e for e in report["errors"])
    # Non-exact round-trip: both root analyses still run.
    assert calls == [3, 1]
