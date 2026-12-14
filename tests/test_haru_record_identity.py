"""HARU record identity (record_id vs evidence_id).

Regression suite for the supersedes ambiguity found
2026-12-14: identical text recorded by sources X and Y
shares one evidence_id (what the evidence is) but must have
two record_ids (which stored record it is).  Correcting X's
record must not supersede Y's independent record.  Crafted
checkpoints must fail referential-integrity validation on
restore; old-format checkpoints (no record_id, bare
evidence-id supersedes) restore only when unambiguous.
"""

import copy
import json

import pytest

from fire_ocean.haru_gate import PASS, validate_memory
from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_types import evidence_id_for


def whole_id(text):
    return evidence_id_for(text, 0, len(text))


def xy_memory():
    m = HaruMemory()
    x = m.add("扉は開いた。", source_id="X")
    y = m.add("扉は開いた。", source_id="Y")
    return m, x, y


# -- Identity separation ----------------------------------------------------


def test_same_text_same_evidence_id_distinct_record_ids():
    _, x, y = xy_memory()
    assert x.evidence_id == y.evidence_id
    assert x.record_id == f"{x.evidence_id}#0"
    assert y.record_id == f"{y.evidence_id}#1"
    assert x.record_id != y.record_id


def test_correction_of_x_only_keeps_y_live():
    """The exact regression: X corrected, Y stays live."""
    m, x, y = xy_memory()
    fixed = m.add_correction(x.record_id, "扉は開かなかった。",
                             source_id="X")
    assert fixed.supersedes == x.record_id

    history = m.history()
    assert [(r["sequence"], r["superseded"]) for r in history] \
        == [(0, True), (1, False), (2, False)]

    rows = m.query("扉")
    by_record = {r["record_id"]: r for r in rows}
    assert by_record[x.record_id]["superseded"] is True
    assert by_record[y.record_id]["superseded"] is False
    assert by_record[fixed.record_id]["superseded"] is False

    stats = m.stats()
    assert stats["records"] == 3
    assert stats["superseded"] == 1
    assert stats["dependency_roots"] == 2
    assert stats["verified_dependency_roots"] == 2
    # Y's live asserted claim vs X's live correction: the
    # contradiction is visible, not silently erased.
    assert len(m.contradictions()) == 1
    assert validate_memory(m).decision == PASS


def test_ambiguous_bare_evidence_id_correction_refused():
    m, x, _ = xy_memory()
    before = m.checkpoint()
    with pytest.raises(ValueError, match="ambiguous"):
        m.add_correction(x.evidence_id, "扉は開かなかった。",
                         source_id="X")
    assert m.checkpoint() == before  # never guesses


def test_unambiguous_bare_evidence_id_still_accepted():
    m = HaruMemory()
    old = m.add("扉は開いた。", source_id="X")
    fixed = m.add_correction(old.evidence_id,
                             "扉は開かなかった。",
                             source_id="X")
    assert fixed.supersedes == old.record_id


def test_unknown_record_id_correction_raises():
    m, x, _ = xy_memory()
    with pytest.raises(KeyError):
        m.add_correction(f"{x.evidence_id}#99", "扉は閉じた。")


def test_duplicate_of_is_record_id():
    m = HaruMemory()
    first = m.add("扉は開いた。", source_id="X")
    dup = m.add("扉は開いた。", source_id="X")
    assert dup.is_duplicate
    assert dup.duplicate_of == first.record_id


def test_checkpoint_carries_record_id_and_round_trips():
    m, x, _ = xy_memory()
    m.add_correction(x.record_id, "扉は開かなかった。",
                     source_id="X")
    checkpoint = m.checkpoint()
    assert [r["record_id"] for r in checkpoint["records"]] == \
        [r.record_id for r in m.records]
    restored = HaruMemory.restore(
        json.loads(m.checkpoint_json()))
    assert restored.checkpoint() == checkpoint
    assert restored.history() == m.history()
    assert restored.stats() == m.stats()


# -- Old checkpoint compatibility -------------------------------------------


def old_format_checkpoint():
    """Checkpoint as written before record_id existed."""
    return {
        "format": "haru-memory-v1",
        "records": [
            {"sequence": 0,
             "evidence_id": whole_id("扉は開いた。"),
             "source_text": "扉は開いた。",
             "supersedes": None,
             "duplicate_of": None,
             "provenance": {"source_id": "X",
                            "derived_from": [],
                            "origin_note": None}},
            {"sequence": 1,
             "evidence_id": whole_id("扉は開いた。"),
             "source_text": "扉は開いた。",
             "supersedes": None,
             "duplicate_of": whole_id("扉は開いた。"),
             "provenance": {"source_id": "X",
                            "derived_from": [],
                            "origin_note": None}},
            {"sequence": 2,
             "evidence_id": whole_id("扉は開かなかった。"),
             "source_text": "扉は開かなかった。",
             "supersedes": whole_id("扉は開いた。"),
             "duplicate_of": None,
             "provenance": {"source_id": "X",
                            "derived_from": [],
                            "origin_note": None}},
        ],
    }


def test_old_checkpoint_restores_and_upgrades():
    # Old supersedes names the shared evidence id, but the
    # duplicate record also carries it... records 0 and 1
    # share the id, so this is ambiguous and must refuse.
    with pytest.raises(ValueError, match="ambiguous"):
        HaruMemory.restore(old_format_checkpoint())


def test_old_checkpoint_unambiguous_restores():
    checkpoint = old_format_checkpoint()
    # Drop the duplicate row; renumber the correction.
    checkpoint["records"] = [
        checkpoint["records"][0],
        {**checkpoint["records"][2], "sequence": 1},
    ]
    restored = HaruMemory.restore(checkpoint)
    assert restored.stats()["records"] == 2
    assert restored.stats()["superseded"] == 1
    history = restored.history()
    assert history[0]["superseded"] is True
    assert history[1]["supersedes"] == history[0]["record_id"]
    # Next checkpoint is upgraded to record_id form and
    # round-trips exactly from there.
    upgraded = restored.checkpoint()
    assert all("record_id" in r for r in upgraded["records"])
    assert HaruMemory.restore(
        json.loads(json.dumps(upgraded))).checkpoint() \
        == upgraded


def test_old_checkpoint_without_provenance_restores():
    checkpoint = {
        "format": "haru-memory-v1",
        "records": [{
            "sequence": 0,
            "evidence_id": whole_id("扉は開いた。"),
            "source_text": "扉は開いた。",
            "supersedes": None,
            "duplicate_of": None,
        }],
    }
    restored = HaruMemory.restore(checkpoint)
    assert restored.stats()["records"] == 1
    assert restored.records[0].record_id == \
        f"{whole_id('扉は開いた。')}#0"


# -- Crafted checkpoint adversarial tests ------------------------------------


def valid_checkpoint():
    m, x, _ = xy_memory()
    m.add_correction(x.record_id, "扉は開かなかった。",
                     source_id="X")
    return m.checkpoint()


def test_restore_rejects_nonexistent_supersedes():
    checkpoint = valid_checkpoint()
    checkpoint["records"][2]["supersedes"] = "ev:doesnotexist#0"
    with pytest.raises(ValueError, match="not an earlier record"):
        HaruMemory.restore(checkpoint)


def test_restore_rejects_future_supersedes():
    checkpoint = valid_checkpoint()
    future = checkpoint["records"][2]["record_id"]
    checkpoint["records"][0]["supersedes"] = future
    with pytest.raises(ValueError, match="not an earlier record"):
        HaruMemory.restore(checkpoint)


def test_restore_rejects_self_supersedes():
    checkpoint = valid_checkpoint()
    own = checkpoint["records"][1]["record_id"]
    checkpoint["records"][1]["supersedes"] = own
    with pytest.raises(ValueError, match="not an earlier record"):
        HaruMemory.restore(checkpoint)


def test_restore_rejects_supersedes_cycle():
    checkpoint = valid_checkpoint()
    # 0 -> 2 -> 0 cycle (also a future reference; either way
    # referential integrity must refuse it).
    checkpoint["records"][0]["supersedes"] = \
        checkpoint["records"][2]["record_id"]
    checkpoint["records"][2]["supersedes"] = \
        checkpoint["records"][0]["record_id"]
    with pytest.raises(ValueError):
        HaruMemory.restore(checkpoint)


def test_restore_rejects_record_id_mismatch():
    checkpoint = valid_checkpoint()
    checkpoint["records"][1]["record_id"] = \
        f"{checkpoint['records'][1]['evidence_id']}#7"
    with pytest.raises(ValueError, match="record_id"):
        HaruMemory.restore(checkpoint)


def test_restore_rejects_duplicate_record_id():
    checkpoint = valid_checkpoint()
    checkpoint["records"].append(
        copy.deepcopy(checkpoint["records"][0]))
    with pytest.raises(ValueError):
        HaruMemory.restore(checkpoint)


def test_restore_rejects_evidence_id_mismatch():
    checkpoint = valid_checkpoint()
    checkpoint["records"][0]["evidence_id"] = "ev:0000000000000000"
    checkpoint["records"][0]["record_id"] = \
        "ev:0000000000000000#0"
    with pytest.raises(ValueError, match="evidence_id"):
        HaruMemory.restore(checkpoint)


def test_restore_rejects_forged_duplicate_of():
    checkpoint = valid_checkpoint()
    # Y's record is not a duplicate; claiming it duplicates
    # X's record (same evidence id, earlier) must not
    # reproduce and is refused.
    checkpoint["records"][1]["duplicate_of"] = \
        checkpoint["records"][0]["record_id"]
    with pytest.raises(ValueError):
        HaruMemory.restore(checkpoint)


def test_restore_rejects_ambiguous_old_supersedes_xy():
    """Old format, X and Y same text, correction by bare id."""
    checkpoint = {
        "format": "haru-memory-v1",
        "records": [
            {"sequence": 0,
             "evidence_id": whole_id("扉は開いた。"),
             "source_text": "扉は開いた。",
             "supersedes": None, "duplicate_of": None,
             "provenance": {"source_id": "X",
                            "derived_from": [],
                            "origin_note": None}},
            {"sequence": 1,
             "evidence_id": whole_id("扉は開いた。"),
             "source_text": "扉は開いた。",
             "supersedes": None, "duplicate_of": None,
             "provenance": {"source_id": "Y",
                            "derived_from": [],
                            "origin_note": None}},
            {"sequence": 2,
             "evidence_id": whole_id("扉は開かなかった。"),
             "source_text": "扉は開かなかった。",
             "supersedes": whole_id("扉は開いた。"),
             "duplicate_of": None,
             "provenance": {"source_id": "X",
                            "derived_from": [],
                            "origin_note": None}},
        ],
    }
    with pytest.raises(ValueError, match="ambiguous"):
        HaruMemory.restore(checkpoint)


def test_restore_is_atomic_on_crafted_checkpoint():
    # A valid prefix must not leak: restore either returns a
    # complete memory or raises; there is no partial object.
    checkpoint = valid_checkpoint()
    checkpoint["records"][2]["supersedes"] = "ev:nope#0"
    with pytest.raises(ValueError):
        HaruMemory.restore(checkpoint)
    # And a clean checkpoint still restores afterwards.
    assert HaruMemory.restore(
        valid_checkpoint()).stats()["records"] == 3
