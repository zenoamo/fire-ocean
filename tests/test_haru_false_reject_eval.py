"""Tradeoff eval invariants (before vs fixed)."""

import importlib.util
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "haru_false_reject_eval",
    Path(__file__).resolve().parents[1]
    / "examples" / "haru_false_reject_eval.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


def test_case_set_balanced():
    assert len(_mod.CASES) >= 60
    assert sum(should for _c, _t, should in _mod.CASES) == 36
    assert sum(not should for _c, _t, should in _mod.CASES) == 36


def test_checker_halves_false_pass_no_extra_false_reject():
    before = _mod.evaluate("before")
    fixed = _mod.evaluate("fixed")
    assert fixed["fp"] < before["fp"]
    assert fixed["fn"] == before["fn"]
    assert fixed["f1"] > before["f1"]
    # Over-abstention is pre-existing (pronoun/hard-true),
    # identical in both modes.
    assert (fixed["over_abstention_rate"]
            == before["over_abstention_rate"] > 0)
    assert fixed["by_category"]["hard-true"]["passed"] == 0
    assert before["by_category"]["hard-true"]["passed"] == 0
    # Speculation adverbs (おそらく…) are held in both modes;
    # the only residual fixed false pass is the markerless
    # metaphor, a documented closed-grammar limitation.
    assert fixed["false_passes"] == ["時間は金だ。"]
    assert "おそらく彼は知っている。" not in before["false_passes"]
