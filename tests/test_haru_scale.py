"""HARU scale indexes (WALL 3): consistency, not wall-clock.

The memory/gate indexes must be observationally identical to
the previous full scans: duplicate detection, supersedes
chains, restore, and root analysis behave exactly as before,
while per-add work no longer scans unrelated history (pinned
here by operation counts / subset sizes, not timings, so the
tests cannot flake).  Timings live in
``examples/haru_scale_bench.py``.  Invented sentences only.
"""

from types import SimpleNamespace

import pytest

import fire_ocean.haru_memory as haru_memory
from fire_ocean.haru_context import integrate
from fire_ocean.haru_gate import validate_context, validate_memory
from fire_ocean.haru_memory import HaruMemory


def assert_indexes_consistent(memory: HaruMemory) -> None:
    """White-box: every index agrees with the record list."""
    records = memory.records
    assert memory._by_record_id == {
        r.record_id: r for r in records}
    assert memory._record_ids == {r.record_id for r in records}
    assert memory._evidence_ids == {
        r.evidence_id for r in records}
    by_evidence: dict[str, list] = {}
    for record in records:
        by_evidence.setdefault(record.evidence_id, []).append(record)
    assert memory._by_evidence == by_evidence
    assert memory._superseded == {
        r.supersedes for r in records if r.supersedes}
    assert memory._successor == {
        r.supersedes: r.record_id for r in records if r.supersedes}
    by_subject: dict[str, list] = {}
    for record in records:
        for claim in record.claims:
            if claim.subject is not None:
                by_subject.setdefault(claim.subject, []).append(
                    (record, claim))
    assert memory._by_subject == by_subject
    stats = memory.stats()
    superseded = {r.supersedes for r in records if r.supersedes}
    live = [r for r in records if not r.is_duplicate
            and r.record_id not in superseded]
    assert stats["duplicates"] == sum(
        1 for r in records if r.is_duplicate)
    assert stats["superseded"] == sum(
        1 for r in records if r.record_id in superseded)
    assert stats["sources"] == len({
        r.provenance.source_id for r in records
        if r.provenance.source_specified})
    assert stats["live_records"] == len(live)
    assert stats["live_sources"] == len({
        r.provenance.source_id for r in live
        if r.provenance.source_specified})


def build_mixed() -> HaruMemory:
    memory = HaruMemory()
    memory.add("猫が庭にいた。", source_id="x")
    memory.add("猫が庭にいた。", source_id="x")       # duplicate
    memory.add("猫が庭にいた。", source_id="y")       # independent
    memory.add("犬が庭にいた。", source_id="x")
    first = memory.records[0]
    memory.add_correction(first.record_id, "猫が屋根にいた。",
                          source_id="x")
    return memory


def test_indexes_consistent_after_add_duplicate_correction():
    memory = build_mixed()
    assert_indexes_consistent(memory)
    assert memory.records[1].duplicate_of == \
        memory.records[0].record_id
    assert memory.records[2].duplicate_of is None
    assert memory.records[4].supersedes == \
        memory.records[0].record_id


def test_indexes_consistent_after_restore_and_signed_restore():
    memory = build_mixed()
    restored = HaruMemory.restore(memory.checkpoint())
    assert_indexes_consistent(restored)
    assert restored.checkpoint() == memory.checkpoint()
    key = b"scale-test-key-0123456789abcdef"
    signed = HaruMemory.restore_signed(
        memory.checkpoint_signed(key), key).memory
    assert_indexes_consistent(signed)
    assert signed.checkpoint() == memory.checkpoint()
    # Restored indexes keep working for later admissions.
    dup = restored.add("犬が庭にいた。", source_id="x")
    assert dup.duplicate_of == restored.records[3].record_id
    assert_indexes_consistent(restored)


def test_duplicate_semantics_unchanged_at_scale():
    memory = HaruMemory()
    for i in range(50):
        memory.add(f"猫{i}が庭にいた。", source_id=f"s{i}")
    original = memory.add("鳥が空を飛んだ。", source_id="x")
    # Same source: duplicate of the original.
    assert memory.add(
        "鳥が空を飛んだ。", source_id="x").duplicate_of == \
        original.record_id
    # Different declared source: separate live record.
    assert memory.add(
        "鳥が空を飛んだ。", source_id="y").duplicate_of is None
    # Unspecified provenance: duplicate (earliest live match).
    assert memory.add("鳥が空を飛んだ。").duplicate_of == \
        original.record_id
    assert_indexes_consistent(memory)


def test_readd_after_supersede_is_not_duplicate_of_dead_record():
    memory = HaruMemory()
    for i in range(20):
        memory.add(f"猫{i}が庭にいた。", source_id=f"s{i}")
    original = memory.add("鳥が空を飛んだ。", source_id="x")
    memory.add_correction(original.record_id, "鳥が海を泳いだ。",
                          source_id="x")
    readded = memory.add("鳥が空を飛んだ。", source_id="x")
    assert readded.duplicate_of is None
    assert_indexes_consistent(memory)


def test_duplicate_check_touches_only_same_evidence_subset(
        monkeypatch):
    memory = HaruMemory()
    for i in range(50):
        memory.add(f"猫{i}が庭にいた。", source_id=f"s{i}")
    memory.add("鳥が空を飛んだ。", source_id="x")
    seen_sizes = []
    original = haru_memory.expected_duplicate_of

    def counting(prior, evidence_id, provenance):
        seen_sizes.append(len(list(prior)))
        return original(prior, evidence_id, provenance)

    monkeypatch.setattr(
        haru_memory, "expected_duplicate_of", counting)
    memory.add("鳥が空を飛んだ。", source_id="x")
    memory.add("魚が川を泳いだ。", source_id="x")
    # Same-evidence candidate(s) only, never all 51 priors;
    # a brand-new text needs no recomputation at all.
    assert seen_sizes == [1]


def test_ambiguous_correction_target_still_refused():
    memory = HaruMemory()
    memory.add("猫が庭にいた。", source_id="x")
    memory.add("猫が庭にいた。", source_id="y")
    with pytest.raises(ValueError, match="ambiguous"):
        memory.add_correction(
            memory.records[0].evidence_id, "猫が屋根にいた。")
    assert_indexes_consistent(memory)


def test_correction_chain_live_head_via_index():
    memory = HaruMemory()
    first = memory.add("猫が庭にいた。", source_id="x")
    second = memory.add_correction(
        first.record_id, "猫が屋根にいた。", source_id="x")
    with pytest.raises(ValueError, match=second.record_id):
        memory.add_correction(
            first.record_id, "猫が海にいた。", source_id="x")
    assert_indexes_consistent(memory)


def test_derived_from_normalization_unchanged():
    memory = HaruMemory()
    parent = memory.add("猫が庭にいた。", source_id="x")
    child = memory.add(
        "犬が庭にいた。", source_id="y",
        derived_from=(parent.evidence_id,))
    # Unambiguous bare evidence id resolves to the record id.
    assert child.provenance.derived_from == (parent.record_id,)
    memory.add("猫が庭にいた。", source_id="z")
    ambiguous = memory.add(
        "鳥が空を飛んだ。", source_id="w",
        derived_from=(parent.evidence_id,))
    # Ambiguous stays bare: unverified placeholder, not expanded.
    assert ambiguous.provenance.derived_from == (
        parent.evidence_id,)
    assert_indexes_consistent(memory)


def test_root_cache_invalidated_by_append():
    memory = HaruMemory()
    memory.add("猫が庭にいた。", source_id="x")
    before = memory.stats()
    assert memory.stats() == before  # cached path, same result
    memory.add("犬が庭にいた。", source_id="y")
    after = memory.stats()
    assert after["records"] == before["records"] + 1
    assert after["dependency_roots"] == \
        before["dependency_roots"] + 1
    rows = memory.query("犬")
    assert rows and rows[0]["dependency_roots"] == ["source:y"]


def test_query_uses_subject_index_in_record_order():
    memory = build_mixed()
    rows = memory.query("猫")
    assert [r["sequence"] for r in rows] == [0, 1, 2, 4]
    assert rows[0]["superseded"] is True
    assert rows[1]["duplicate"] is True
    assert memory.query("象") == []


def test_validate_context_permutations_capped_above_four():
    texts = [f"猫{i}が庭にいた。" for i in range(50)]
    report = validate_context(integrate(texts), texts)
    check = report.check("order_invariance")
    assert check is not None and check.status == "PASS"
    # Hard cap, not O(n) rotations: 12 sampled orderings.
    assert "checked 12 permutations" in check.reason


def test_validate_context_exhaustive_up_to_four_unchanged():
    texts = ["扉は開いた。", "扉は開かなかった。", "猫は動物だ。"]
    report = validate_context(integrate(texts), texts)
    check = report.check("order_invariance")
    assert check is not None
    assert "6 permutations" in check.reason


def test_validate_memory_tampered_supersedes_target_fails():
    """Supersedes naming an expected id no record carries.

    Previously this raised StopIteration from a ``next()``
    scan; the gate must FAIL on tampered objects, not raise.
    """
    memory = HaruMemory()
    first = memory.add("猫が庭にいた。", source_id="x")
    memory.add_correction(first.record_id, "猫が屋根にいた。",
                          source_id="x")
    tampered_first = SimpleNamespace(
        sequence=first.sequence,
        evidence_id=first.evidence_id,
        record_id="ev:tampered#0",
        source_text=first.source_text,
        claims=first.claims,
        time_words=first.time_words,
        supersedes=None,
        duplicate_of=None,
        provenance=first.provenance,
    )
    fake = SimpleNamespace(
        records=(tampered_first, memory.records[1]),
        contradictions=lambda: ())
    report = validate_memory(fake)
    assert report.decision == "FAIL"
    check = report.check("memory_records")
    assert check is not None and "not" in check.reason


def test_validate_memory_still_passes_mixed_memory():
    report = validate_memory(build_mixed())
    assert report.decision == "PASS"
