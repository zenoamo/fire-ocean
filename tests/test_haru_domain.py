"""Unknown-domain generalisation + non-actualised modality.

80 invented cases (5 domains x 16, half asserted facts, half
non-facts) in ``examples/haru_domain_eval.py``.  Before the
independent checker recognised non-actualised modality
(obligation / plan / intention / forecast / necessity /
attributed assessment), 11 of the 40 non-facts were admitted
as facts (fp=11, fn=0, precision 0.784); 10 of those 11 were
clause-final べきだ / 予定だ / つもりだ / 見通しだ /
見込みだ / 必要がある / とされる forms the language layer
asserts and the checker had no category for.  The mechanism
is entity-agnostic (no domain wordlists): position-aware
clause-final modality cues in ``haru_independent`` only.

The one remaining false pass is documented, not hidden:
金利が上がれば株価は下がる (verb stem 上が + れば, no comma)
is asserted by the language layer and the independent
conditional rule shares the same host exclusion (が before
れば is treated as a particle, not a verb stem), so neither
grammar sees the conditional.  That is a separate mechanism
from non-actualised modality and is left as a known failure.
"""

import hashlib
import importlib.util
from collections import Counter
from pathlib import Path

import pytest

from fire_ocean.haru_independent import validate_independent
from fire_ocean.haru_language import analyze
from fire_ocean.haru_types import (
    AssertedClaim,
    HaruLanguageResult,
    SourceSpan,
)

_spec = importlib.util.spec_from_file_location(
    "haru_domain_eval",
    Path(__file__).resolve().parents[1]
    / "examples" / "haru_domain_eval.py")
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)


def _crafted(text, span_text=None):
    """An asserted result as a blind-spotted producer emits it."""
    if span_text is None:
        span_text = text.rstrip("。")
    start = text.index(span_text)
    end = start + len(span_text)
    digest = hashlib.sha256(
        f"{start}:{end}\n{text}".encode("utf-8")).hexdigest()
    claim = AssertedClaim(
        span=SourceSpan(start, end, span_text),
        evidence_id=f"ev:{digest[:16]}")
    return HaruLanguageResult(
        language_id="haru-language-v1", source_text=text,
        claims=(claim,))


def _held(report):
    check = report.check("independent_held_cues")
    assert check is not None
    return check


# -- Domain eval set ---------------------------------------------------------

def test_case_set_balanced_per_domain():
    assert len(_mod.CASES) == 80
    per_domain = Counter(d for d, _c, _t, _s in _mod.CASES)
    assert per_domain == {
        "medical": 16, "legal": 16, "sports": 16,
        "cooking": 16, "finance": 16}
    for domain in per_domain:
        should = [s for d, _c, _t, s in _mod.CASES
                  if d == domain]
        assert sum(should) == 8
        assert sum(not s for s in should) == 8


def test_domain_eval_false_pass_and_reject():
    result = _mod.evaluate()
    assert result["n"] == 80
    assert result["fn"] == 0
    assert result["recall"] == 1.0
    # 11 -> 1 false passes; the survivor is the documented
    # clause-internal がれば conditional (see module docstring).
    assert result["fp"] == 1
    assert [r["text"] for r in result["false_passes"]] == [
        "金利が上がれば株価は下がる。"]
    for domain, summary in result["by_domain"].items():
        assert summary["fn"] == 0, domain
        assert summary["fp"] == (1 if domain == "finance"
                                 else 0), domain


# -- Non-actualised modality: crafted asserted claims FAIL -------------------

@pytest.mark.parametrize("text", [
    "彼は毎日薬を飲むべきだ。",          # obligation べきだ
    "彼は行くべきです。",                # obligation polite
    "彼は行くべきではない。",            # negated obligation
    "薬を飲まなければならない。",        # obligation なければ
    "ここで泳いではいけない。",          # prohibition では
    "早く寝たほうがいい。",              # advice ほうがいい
    "手術が必要だ。",                    # necessity 必要だ
    "予熱する必要がある。",              # necessity 必要がある
    "彼は来週退院する予定だ。",          # plan 予定だ
    "彼は来る予定だった。",              # past plan
    "彼は次の試合に出場するつもりだ。",  # intention つもりだ
    "チームは優勝する見通しだ。",        # forecast 見通しだ
    "金利は上がる見込みだ。",            # forecast 見込みだ
    "利益は増える予想です。",            # forecast 予想です
    "この条項は無効だとされる。",        # attributed とされる
    "この治療法は有効だとみられる。",    # attributed とみられる
    "増員する方針だ。",                  # prospective する方針だ
    "彼は参加する意向だ。",              # prospective する意向だ
    "来月転勤することになった。",        # decided, not actual
])
def test_asserted_non_actualised_modality_fails(text):
    report = validate_independent(text, _crafted(text))
    assert report.decision == "FAIL", report.to_dict()
    assert "non_actualised_modality" in _held(report).reason


@pytest.mark.parametrize("text,span_text", [
    # Modality cue trimmed off the span end still scopes.
    ("彼は来週退院する予定だ。", "彼は来週退院する"),
    ("彼は毎日薬を飲むべきだ。", "彼は毎日薬を飲む"),
    ("金利は上がる見込みだ。", "金利は上がる"),
    ("この条項は無効だとされる。", "この条項は無効だ"),
])
def test_trimmed_non_actualised_cue_still_fails(text, span_text):
    report = validate_independent(
        text, _crafted(text, span_text=span_text))
    assert report.decision == "FAIL", report.to_dict()
    assert _held(report).status == "FAIL"


# -- Precision: same nouns, plain claims, other kinds ------------------------

@pytest.mark.parametrize("text", [
    "予定表は壁にある。",        # 予定表, not clause-final 予定だ
    "結果は予想外だ。",          # 予想外, not 予想だ
    "この計画は大きい。",        # bare 計画 noun, no verb host
    "患者の体温は38.5度だ。",    # domain numeric fact
    "株価は3200円だ。",          # domain numeric fact
])
def test_precision_guards_do_not_fail(text):
    report = validate_independent(text, analyze(text))
    assert report.counts["FAIL"] == 0, report.to_dict()
    assert _held(report).status == "PASS"


@pytest.mark.parametrize("text", [
    "雨が降ったら行くべきだ。",   # conditional consequent
    "症状が悪化すれば、入院が必要だ。",  # conditional necessity
    "彼は行くべきだと言った。",   # reported obligation
])
def test_non_actualised_in_held_kinds_not_failed(text):
    report = validate_independent(text, analyze(text))
    assert report.counts["FAIL"] == 0, report.to_dict()
