"""Provenance strengthening: downgrade-only independence.

Near-duplicate content under different source ids must not
count as independent; genuinely different texts must keep
counting; nothing here may upgrade independence.  All texts
and sources below are invented fixtures.
"""

import json
from types import SimpleNamespace

import pytest

from fire_ocean.haru_provenance import (
    DEFAULT_SIMILARITY_THRESHOLD,
    IndependenceRecord,
    Observation,
    Provenance,
    SourceIdentity,
    SourceRegistry,
    analyze_independence,
    content_fingerprint,
    normalize_for_fingerprint,
    shingle_jaccard,
)

# Invented near-duplicate pair: one word differs.
TEXT_A = ("市内の図書館では来月から新しい展示が始まり、地域の歴史を"
          "紹介する資料が多数公開される予定だと担当者が発表した。")
TEXT_B = ("市内の図書館では来月から新しい展示が始まり、地域の歴史を"
          "紹介する資料が多数公開される予定だと関係者が発表した。")
# Genuinely different invented text.
TEXT_C = ("港では朝から漁船が次々と戻り、市場には新鮮な魚が並んで"
          "買い物客でにぎわっていた。")


def rec(record_id, text, source=None, at=None, derived_from=()):
    return IndependenceRecord(
        record_id=record_id, text=text,
        provenance=Provenance(
            source_id=source, derived_from=tuple(derived_from)),
        observed_at=at)


def registry_xy():
    registry = SourceRegistry()
    registry.register("X", 100, declared_name="Alpha News",
                      declared_org="Alpha Media")
    registry.register("Y", 200, declared_name="Beta Wire",
                      declared_org="Beta Press")
    return registry


# -- Content suspicion -----------------------------------------------------

def test_near_duplicate_republication_flagged_not_independent():
    report = analyze_independence(
        [rec("A", TEXT_A, "X", at=1000),
         rec("B", TEXT_B, "Y", at=2000)],
        registry=registry_xy())
    assert report.declared_roots == {"source:X", "source:Y"}
    # Suspicious pair: ONE effective root with a flag, and
    # ZERO verified roots -- never counted as independent.
    assert report.effective_roots == {
        "suspicious:source:X+source:Y"}
    assert report.effective_root_count == 1
    assert report.verified_root_count == 0
    assert report.root_by_record["A"] == \
        report.root_by_record["B"] == report.effective_roots
    assert set(report.suspicious_record_ids) == {"A", "B"}
    assert set(report.unverified_record_ids) == {"A", "B"}
    (flag,) = report.flags
    assert flag.kind == "possible_republication"
    assert flag.earlier_record_id == "A"
    assert flag.later_record_id == "B"
    assert flag.timing_relation == "later"
    assert DEFAULT_SIMILARITY_THRESHOLD <= flag.similarity < 1.0
    assert flag.source_ids == ("X", "Y")
    json.dumps(report.to_dict())  # JSON-serializable


def test_identical_content_later_flagged_similarity_one():
    report = analyze_independence(
        [rec("A", TEXT_A, "X", at=1000),
         rec("B", TEXT_A, "Y", at=1000 + 60)])
    (flag,) = report.flags
    assert flag.kind == "possible_republication"
    assert flag.similarity == 1.0
    assert report.verified_root_count == 0
    assert report.effective_root_count == 1


def test_genuinely_different_texts_remain_two_roots():
    report = analyze_independence(
        [rec("A", TEXT_A, "X", at=1000),
         rec("C", TEXT_C, "Y", at=2000)],
        registry=registry_xy())
    assert report.flags == ()
    assert report.verified_roots == {"source:X", "source:Y"}
    assert report.verified_root_count == 2
    assert report.effective_root_count == 2
    assert report.unverified_record_ids == ()


def test_same_source_duplicates_unchanged():
    report = analyze_independence(
        [rec("A", TEXT_A, "X", at=1000),
         rec("B", TEXT_B, "X", at=2000),
         rec("C", TEXT_A, "X", at=3000)])
    assert report.flags == ()
    assert report.effective_roots == {"source:X"}
    assert report.verified_root_count == 1


def test_declared_derivation_not_punished():
    # Y honestly declares derivation from A: roots already
    # collapse to X, similarity adds no suspicion/taint.
    report = analyze_independence(
        [rec("A", TEXT_A, "X", at=1000),
         rec("B", TEXT_B, "Y", at=2000, derived_from=("A",))])
    assert report.flags == ()
    assert report.effective_roots == {"source:X"}
    assert report.verified_root_count == 1


def test_unspecified_copy_does_not_taint_specified_source():
    report = analyze_independence(
        [rec("A", TEXT_A, "X", at=1000),
         rec("B", TEXT_A, None, at=2000)])
    assert report.flags == ()
    assert report.verified_roots == {"source:X"}
    assert report.unverified_record_ids == ("B",)


def test_suspicious_pair_plus_independent_third():
    report = analyze_independence(
        [rec("A", TEXT_A, "X", at=1000),
         rec("B", TEXT_B, "Y", at=2000),
         rec("C", TEXT_C, "Z", at=1500)])
    assert report.effective_root_count == 2
    # Only the unsuspicious distinct root counts as verified.
    assert report.verified_roots == {"source:Z"}
    assert report.verified_root_count == 1


def test_suspicion_merges_transitively():
    # Shingle size 1: A~B = 16/20 = 0.8, B~C = 15/16,
    # A~C = 15/20 = 0.75 (below threshold), yet all merge.
    report = analyze_independence(
        [rec("A", "abcdefghijklmnopqrst", "X"),
         rec("B", "abcdefghijklmnop", "Y"),
         rec("C", "abcdefghijklmno", "Z")],
        shingle_size=1, min_fingerprint_chars=0)
    assert report.effective_root_count == 1
    assert report.verified_root_count == 0
    assert set(report.suspicious_record_ids) == {"A", "B", "C"}


def test_duplicate_record_id_instances_still_compared():
    # Identical text keyed by one shared id under X and Y.
    report = analyze_independence(
        [rec("ev:same", TEXT_A, "X", at=1000),
         rec("ev:same", TEXT_A, "Y", at=2000)])
    assert report.effective_root_count == 1
    assert report.verified_root_count == 0
    assert len(report.record_reports) == 2


# -- Timing ----------------------------------------------------------------

def test_no_timestamps_timing_unknown():
    report = analyze_independence(
        [rec("A", TEXT_A, "X"), rec("B", TEXT_B, "Y")])
    (flag,) = report.flags
    assert flag.kind == "near_duplicate_suspicion"
    assert flag.timing_relation == "unknown"
    assert flag.earlier_record_id is None
    assert report.verified_root_count == 0


def test_simultaneous_timestamps_not_republication():
    report = analyze_independence(
        [rec("A", TEXT_A, "X", at=1000),
         rec("B", TEXT_B, "Y", at=1000)])
    (flag,) = report.flags
    assert flag.kind == "near_duplicate_suspicion"
    assert flag.timing_relation == "simultaneous"


def test_timing_direction_follows_timestamps_not_input_order():
    report = analyze_independence(
        [rec("B", TEXT_B, "Y", at=2000),
         rec("A", TEXT_A, "X", at=1000)])
    (flag,) = report.flags
    assert flag.kind == "possible_republication"
    assert flag.earlier_record_id == "A"
    assert flag.later_record_id == "B"
    assert flag.record_ids == ("A", "B")


def test_iso_string_timestamps_compare():
    report = analyze_independence(
        [rec("A", TEXT_A, "X", at="2026-12-14T09:00:00+09:00"),
         rec("B", TEXT_B, "Y", at="2026-12-14T10:00:00+09:00")])
    assert report.flags[0].kind == "possible_republication"


def test_mixed_timestamp_categories_raise():
    with pytest.raises(ValueError):
        analyze_independence(
            [rec("A", TEXT_A, "X", at=1000),
             rec("B", TEXT_B, "Y",
                 at="2026-12-14T10:00:00+09:00")])


# -- Threshold boundary ------------------------------------------------------

def test_threshold_boundary_is_inclusive():
    # Shingle size 1: 16/20 = 0.8 exactly -> flagged;
    # 15/20 = 0.75 -> not flagged at the default threshold.
    at_boundary = analyze_independence(
        [rec("A", "abcdefghijklmnopqrst", "X"),
         rec("B", "abcdefghijklmnop", "Y")],
        shingle_size=1, min_fingerprint_chars=0)
    assert at_boundary.flags[0].similarity == \
        pytest.approx(0.8)
    assert at_boundary.verified_root_count == 0
    below = analyze_independence(
        [rec("A", "abcdefghijklmnopqrst", "X"),
         rec("B", "abcdefghijklmno", "Y")],
        shingle_size=1, min_fingerprint_chars=0)
    assert below.flags == ()
    assert below.verified_root_count == 2
    # A caller-lowered threshold flags the same pair.
    lowered = analyze_independence(
        [rec("A", "abcdefghijklmnopqrst", "X"),
         rec("B", "abcdefghijklmno", "Y")],
        shingle_size=1, similarity_threshold=0.75,
        min_fingerprint_chars=0)
    assert lowered.verified_root_count == 0


def test_paraphrase_below_threshold_not_flagged_limit():
    # Documented limit, not a success claim: a paraphrase
    # evades fingerprinting and keeps both roots.  Dissimilar
    # text is never proof of independence.
    paraphrase = ("来月、市立図書館で地域史の資料を集めた展示が"
                  "新たに始まる見通しだと、職員が明らかにした。")
    assert shingle_jaccard(TEXT_A, paraphrase) < \
        DEFAULT_SIMILARITY_THRESHOLD
    report = analyze_independence(
        [rec("A", TEXT_A, "X", at=1000),
         rec("B", paraphrase, "Y", at=2000)])
    assert report.flags == ()
    assert report.verified_root_count == 2


def test_min_fingerprint_chars_can_exempt_short_phrases():
    pair = [rec("A", "扉は開いた。", "X", at=1000),
            rec("B", "扉は開いた。", "Y", at=2000)]
    # Default (20): identical short text is too weak as
    # copying evidence and is exempt.
    assert analyze_independence(pair).verified_root_count == 2
    strict = analyze_independence(pair, min_fingerprint_chars=0)
    assert strict.verified_root_count == 0
    exempt = analyze_independence(pair, min_fingerprint_chars=20)
    assert exempt.flags == ()
    assert exempt.verified_root_count == 2


def test_invalid_analysis_parameters_raise():
    pair = [rec("A", TEXT_A, "X"), rec("B", TEXT_C, "Y")]
    for kwargs in ({"similarity_threshold": 0},
                   {"similarity_threshold": 1.5},
                   {"similarity_threshold": True},
                   {"shingle_size": 0},
                   {"shingle_size": 2.5},
                   {"min_fingerprint_chars": -1},
                   {"registry": {"X": {}}}):
        with pytest.raises(ValueError):
            analyze_independence(pair, **kwargs)


# -- Fingerprint primitives --------------------------------------------------

def test_fingerprint_normalization():
    assert normalize_for_fingerprint("Ａｂｃ、 Def。") == "abcdef"
    assert shingle_jaccard("Hello, world!", "hello world") == 1.0
    assert shingle_jaccard("", "abc") == 0.0
    assert shingle_jaccard("。", "、") == 0.0
    assert content_fingerprint("ab") == frozenset({"ab"})
    assert content_fingerprint("。。。") == frozenset()
    with pytest.raises(ValueError):
        shingle_jaccard("a", "b", shingle_size=0)


# -- Source registry ---------------------------------------------------------

def test_registry_round_trip_checkpoint_dict():
    registry = registry_xy()
    registry.register("Z", "2026-12-01T00:00:00+09:00")
    payload = json.loads(json.dumps(registry.to_dict()))
    restored = SourceRegistry.from_dict(payload)
    assert restored == registry
    assert restored.to_checkpoint() == registry.to_checkpoint()
    assert SourceRegistry.from_checkpoint(payload) == registry
    assert [i.source_id for i in restored.identities] == \
        ["X", "Y", "Z"]
    assert restored.get("X").declared_org == "Alpha Media"
    assert restored.get("missing") is None
    assert "X" in registry and "missing" not in registry
    assert len(registry) == 3
    assert SourceRegistry.from_dict(None).identities == ()


def test_registry_reregistration_rules():
    registry = SourceRegistry()
    first = registry.register("X", 200)
    assert first.declared_name is None
    # Fill in a missing name; first_seen keeps the earliest.
    merged = registry.register(
        "X", 300, declared_name="Alpha News")
    assert merged.first_seen == 200
    assert merged.declared_name == "Alpha News"
    earlier = registry.register(
        "X", 100, declared_name="alpha news")
    assert earlier.first_seen == 100
    assert len(registry) == 1
    with pytest.raises(ValueError):
        registry.register("X", 400, declared_name="Other News")
    with pytest.raises(ValueError):
        registry.register("", 100)
    with pytest.raises(ValueError):
        registry.register("Y", True)  # bool is not a timestamp
    with pytest.raises(ValueError):
        SourceIdentity(source_id="Y", first_seen=float("nan"))


def test_registry_from_dict_strict():
    good = registry_xy().to_dict()
    with pytest.raises(ValueError):
        SourceRegistry.from_dict({**good, "extra": 1})
    with pytest.raises(ValueError):
        SourceRegistry.from_dict(
            {"format": "other-v9", "sources": []})
    with pytest.raises(ValueError):
        SourceRegistry.from_dict({"sources": "X"})
    duplicated = {"sources": [good["sources"][0],
                              good["sources"][0]]}
    with pytest.raises(ValueError):
        SourceRegistry.from_dict(duplicated)
    with pytest.raises(ValueError):
        SourceRegistry.from_dict(
            {"sources": [{"source_id": "X"}]})  # no first_seen
    with pytest.raises(ValueError):
        SourceRegistry.from_dict(
            {"sources": [{"source_id": "X", "first_seen": 1,
                          "verified": True}]})


def test_unregistered_source_downgraded_only_with_registry():
    pair = [rec("A", TEXT_A, "X", at=1000),
            rec("C", TEXT_C, "Y", at=2000)]
    assert analyze_independence(pair).verified_root_count == 2
    partial = SourceRegistry()
    partial.register("X", 100)
    report = analyze_independence(pair, registry=partial)
    assert report.verified_roots == {"source:X"}
    assert [f.kind for f in report.flags] == \
        ["unregistered_source"]
    assert report.flags[0].source_ids == ("Y",)
    assert report.unverified_record_ids == ("C",)
    # Effective roots are not merged away, only unverified.
    assert report.effective_root_count == 2


def test_registration_never_upgrades():
    registry = registry_xy()
    # Registered sources with near-duplicate content stay
    # suspicious; unspecified provenance stays unverified.
    suspicious = analyze_independence(
        [rec("A", TEXT_A, "X", at=1000),
         rec("B", TEXT_B, "Y", at=2000)], registry=registry)
    assert suspicious.verified_root_count == 0
    unspecified = analyze_independence(
        [rec("A", TEXT_A, None), rec("C", TEXT_C, None)],
        registry=registry)
    assert unspecified.verified_root_count == 0
    assert set(unspecified.unverified_record_ids) == {"A", "C"}


def test_shared_declared_org_alias_merged():
    registry = SourceRegistry()
    registry.register("X", 100, declared_name="Alpha News",
                      declared_org="Same Media Group")
    registry.register("Y", 200, declared_name="Beta Wire",
                      declared_org="same media group")
    report = analyze_independence(
        [rec("A", TEXT_A, "X", at=1000),
         rec("C", TEXT_C, "Y", at=2000)],
        registry=registry)
    assert [f.kind for f in report.flags] == \
        ["shared_declared_identity"]
    assert report.effective_root_count == 1
    assert report.verified_root_count == 0


def test_record_before_source_first_seen_taints_root():
    registry = SourceRegistry()
    registry.register("X", 5000)
    registry.register("Y", 100)
    report = analyze_independence(
        [rec("A", TEXT_A, "X", at=1000),
         rec("C", TEXT_C, "Y", at=2000)],
        registry=registry)
    assert [f.kind for f in report.flags] == \
        ["record_before_source_first_seen"]
    assert report.verified_roots == {"source:Y"}
    assert report.unverified_record_ids == ("A",)


# -- Input shapes / selection ------------------------------------------------

def test_input_shapes_observation_dict_and_duck_record():
    observations = [
        Observation(TEXT_A, Provenance(source_id="X")),
        Observation(TEXT_C, Provenance(source_id="Y")),
    ]
    assert analyze_independence(
        observations).verified_root_count == 2
    dicts = [
        {"record_id": "A", "source_text": TEXT_A,
         "provenance": {"source_id": "X",
                        "derived_from": [],
                        "origin_note": None},
         "observed_at": 1000},
        {"evidence_id": "ev:b", "sequence": 1,
         "source_text": TEXT_B, "source_id": "Y",
         "observed_at": 2000},
    ]
    report = analyze_independence(dicts)
    assert report.verified_root_count == 0
    assert report.flags[0].kind == "possible_republication"
    duck = [
        SimpleNamespace(
            record_id="A", source_text=TEXT_A,
            provenance=Provenance(source_id="X"),
            observed_at=1000),
        SimpleNamespace(
            evidence_id="ev:c", sequence=1, source_text=TEXT_C,
            provenance=Provenance(source_id="Y")),
    ]
    assert analyze_independence(duck).verified_root_count == 2
    # Plain strings: unspecified provenance, never verified.
    assert analyze_independence(
        [TEXT_A, TEXT_C]).verified_root_count == 0


def test_selected_subset_and_unknown_selected_id():
    records = [rec("A", TEXT_A, "X", at=1000),
               rec("B", TEXT_B, "Y", at=2000),
               rec("C", TEXT_C, "Z", at=1500)]
    subset = analyze_independence(
        records, selected_record_ids=["A", "C"])
    assert subset.flags == ()
    assert subset.verified_root_count == 2
    assert set(subset.root_by_record) == {"A", "C"}
    unknown = analyze_independence(
        records, selected_record_ids=["A", "missing"])
    assert unknown.root_by_record["missing"] == \
        frozenset({"derived:missing"})
    assert "missing" in unknown.unverified_record_ids
    assert unknown.verified_roots == {"source:X"}


def test_empty_and_textless_records():
    empty = analyze_independence([])
    assert empty.effective_root_count == 0
    assert empty.verified_root_count == 0
    textless = analyze_independence(
        [IndependenceRecord("A", None,
                            Provenance(source_id="X")),
         IndependenceRecord("B", None,
                            Provenance(source_id="Y"))])
    assert textless.flags == ()
    assert textless.verified_root_count == 2
    with pytest.raises(ValueError):
        IndependenceRecord("A", TEXT_A,
                           Provenance(source_id="X"),
                           observed_at=float("inf"))
