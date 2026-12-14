"""HARU memory layer (layer 4, new implementation 2026-12-14).

Invented sentences only.  Checks append-only history,
supersedes, duplicates, incremental processing, and exact
checkpoint/restore round-trip.
"""

import json

import pytest

from fire_ocean.haru_memory import HaruMemory


def test_append_and_query_with_provenance():
    m = HaruMemory()
    record = m.add("扉は開いた。")
    assert record.sequence == 0
    rows = m.query("扉")
    assert len(rows) == 1
    assert rows[0]["evidence_id"] == record.evidence_id
    assert rows[0]["source_text"] == "扉は開いた。"
    assert rows[0]["superseded"] is False


def test_duplicate_detected_not_independent():
    m = HaruMemory()
    m.add("扉は開いた。")
    dup = m.add("扉は開いた。")
    assert dup.is_duplicate
    assert m.stats()["duplicates"] == 1
    # Duplicate does not create a contradiction or extra view.
    assert m.contradictions() == ()


def test_supersedes_preserves_history():
    m = HaruMemory()
    old = m.add("扉は開いた。")
    m.add_correction(old.evidence_id, "扉は開かなかった。")
    history = m.history()
    assert len(history) == 2                 # nothing overwritten
    assert history[0]["superseded"] is True
    assert history[1]["supersedes"] == old.record_id
    rows = m.query("扉")
    assert [r["superseded"] for r in rows] == [True, False]


def test_correction_removes_contradiction_from_current_view():
    m = HaruMemory()
    old = m.add("扉は開いた。")
    m.add("窓は閉まった。")
    m.add("扉は開かなかった。")
    assert len(m.contradictions()) == 1
    m.add_correction(old.evidence_id, "扉は開かなかった。朝のことだ。")
    assert m.contradictions() == ()
    assert len(m.history()) == 4             # history intact


def test_unknown_correction_target_raises():
    m = HaruMemory()
    with pytest.raises(KeyError):
        m.add_correction("ev:doesnotexist", "扉は開いた。")


def test_incremental_no_reprocessing():
    m = HaruMemory()
    for text in ["扉は開いた。", "猫が庭にいた。", "窓は閉まった。"]:
        m.add(text)
    assert m.stats()["texts_processed"] == 3
    m.query("扉")
    m.contradictions()
    m.history()
    assert m.stats()["texts_processed"] == 3  # reads don't reprocess


def test_checkpoint_restore_exact_round_trip():
    m = HaruMemory()
    old = m.add("扉は開いた。")
    m.add("扉は開いた。")                      # duplicate
    m.add("猫が庭にいた。")
    # Duplicate shares the evidence id, so the correction
    # names the record_id.
    m.add_correction(old.record_id, "扉は開かなかった。")
    checkpoint = m.checkpoint()
    restored = HaruMemory.restore(
        json.loads(m.checkpoint_json()))
    assert restored.checkpoint() == checkpoint
    assert restored.history() == m.history()
    assert restored.stats()["records"] == m.stats()["records"]


def test_restore_rejects_unknown_format():
    with pytest.raises(ValueError):
        HaruMemory.restore({"format": "nope", "records": []})


def test_memory_contradiction_across_records():
    m = HaruMemory()
    # Time-word-prefixed clauses are held by layer 1 (unknown
    # fragment) and now refused by the gated add; use the
    # clean in-clause time-word form.
    m.add("扉は昨日開いた。")
    m.add("扉は今日開かなかった。")
    assert m.contradictions() == ()          # different times
    m.add("扉は開かなかった。")
    assert len(m.contradictions()) == 1      # unseparated time
