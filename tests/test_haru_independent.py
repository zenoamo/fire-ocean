"""Tests for the HARU independent checker (common-cause guard).

The gate recomputes with the same layer-1/layer-2 code that
produced a result, so a shared cue-grammar blind spot would
PASS by agreement.  These tests craft results *as if* such a
blind spot had produced them (asserted claims carrying held
cues, trimmed framing, wrong ids) and require the separate
checker -- which imports neither haru_language nor
haru_structure -- to FAIL them on its own.  Clean examples go
through the real ``analyze`` to prove precision: wish
読みたい vs speculation みたいだ, purpose ように vs simile
のように, 買ってきた/かもめ/たらこ/さよなら/危ない must not
false-positive.  Invented sentences only.
"""

import ast
import hashlib
from dataclasses import replace
from pathlib import Path

import pytest

from fire_ocean.haru_gate import (
    FAIL,
    HOLD,
    NA,
    PASS,
    UNVERIFIED,
    admit_to_memory,
    validate_language_result,
)
from fire_ocean.haru_independent import validate_independent
from fire_ocean.haru_language import analyze
from fire_ocean.haru_memory import HaruMemory
from fire_ocean.haru_types import (
    AssertedClaim,
    ConditionalClaim,
    HaruLanguageResult,
    NegatedClaim,
    ReportedClaim,
    SourceSpan,
    UncertainClaim,
    Unknown,
)


def _evidence_id(text, start, end):
    # Spec formula, written out in the test as well.
    digest = hashlib.sha256(
        f"{start}:{end}\n{text}".encode("utf-8")).hexdigest()
    return f"ev:{digest[:16]}"


def _crafted(text, claim_type=AssertedClaim, span_text=None,
             **fields):
    """A result as a blind-spotted producer might emit it."""
    if span_text is None:
        span_text = text.rstrip("。")
    start = text.index(span_text)
    end = start + len(span_text)
    fields.setdefault("evidence_id", _evidence_id(text, start, end))
    claim = claim_type(
        span=SourceSpan(start, end, span_text), **fields)
    return HaruLanguageResult(
        language_id="haru-language-v1", source_text=text,
        claims=(claim,))


def _held(report):
    check = report.check("independent_held_cues")
    assert check is not None
    return check


# -- Import boundary ---------------------------------------------------------

def test_independent_module_imports_no_language_or_structure():
    source = (Path(__file__).resolve().parent.parent
              / "fire_ocean" / "haru_independent.py")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    imported = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            imported.append(node.module or "")
    assert imported, "expected at least the haru_types import"
    for module in imported:
        assert not module.endswith("haru_language"), module
        assert not module.endswith("haru_structure"), module
        assert not module.endswith("haru_gate"), module


# -- Clean examples PASS (through the real analyze) --------------------------

@pytest.mark.parametrize("text", [
    "扉は開いた。",                       # asserted
    "扉は開かなかった。",                 # negated
    "猫は動物ではない。",                 # negated
    "天気予報によると、明日は雨だ。",     # reported
    "雨が降ったら、家にいる。",           # conditional
    "学生なら、割引がある。",             # conditional
    "雨が降ると、家にいる。",             # conditional と
    "私は海に行きたい。",                 # uncertain wish
    "明日晴れるといいな。",               # uncertain wish
    "雨の恐れがある。",                   # uncertain speculation
    "物語では、竜は空を飛んだ。",         # uncertain fiction
    "「扉は開いた」と先生は言った。",     # reported quote
    "本を読みたいが、時間がない。",       # wish + negated
    "雨が降ったが、明日は晴れてほしい。",  # asserted + wish clause
    "明日は晴れてほしいが、雨が降った。",  # wish clause + asserted
    "昨日、扉は開いた。",                 # leading time clause
])
def test_clean_examples_pass(text):
    report = validate_independent(text, analyze(text))
    assert report.decision == PASS, report.to_dict()
    assert report.counts[FAIL] == 0


@pytest.mark.parametrize("text", [
    "彼は泳げるように練習した。",   # purpose ように, not simile
    "太郎は本を買ってきた。",       # te-form って, not hearsay
    "かもめは飛んだ。",             # かもめ, not かも
    "太郎はたらこを食べた。",       # たらこ, not conditional
    "太郎はさよならを言った。",     # さよなら, not conditional
    "この道は危ない。",             # lexical ない
    "この道は危なかった。",         # lexical past, not negation
    "水は少ない。",                 # lexical ない
    "場合によっては中止だ。",       # 場合によって, not conditional
    "太郎は行くと約束した。",       # quotative と, not conditional
    "太郎はピアノをならった。",     # ならった, not conditional
    "何か起きた。",                 # indefinite 何か, not question
    "太郎は「本」を読んだ。",       # quoted title, not speech
    "嵐のような人が来た。",         # embedded ような, not simile
])
def test_precision_guards_do_not_fail(text):
    report = validate_independent(text, analyze(text))
    assert report.counts[FAIL] == 0, report.to_dict()
    assert _held(report).status == PASS


def test_wish_tai_is_not_speculation_mitai():
    # 読みたい contains the substring みたい across stem+たい;
    # it is a wish.  来るみたいだ is speculation.  Both held,
    # neither plain -- and the checker labels them apart.
    wish = validate_independent(
        "本を読みたいが、時間がない。",
        analyze("本を読みたいが、時間がない。"))
    assert wish.decision == PASS
    crafted_wish = _crafted("本を読みたい。")
    assert _held(validate_independent(
        "本を読みたい。", crafted_wish)).status == FAIL
    assert "wish" in _held(validate_independent(
        "本を読みたい。", crafted_wish)).reason
    crafted_spec = _crafted("太郎は来るみたいだ。")
    reason = _held(validate_independent(
        "太郎は来るみたいだ。", crafted_spec)).reason
    assert "speculation" in reason


def test_purpose_youni_asserted_but_simile_held():
    purpose = "太郎は泳げるように練習した。"
    assert validate_independent(
        purpose, analyze(purpose)).counts[FAIL] == 0
    simile = _crafted("太郎は嵐のように走った。")
    assert _held(validate_independent(
        "太郎は嵐のように走った。", simile)).status == FAIL


# -- Adversarial: held cues asserted as plain --------------------------------

@pytest.mark.parametrize("text", [
    "扉は開いたらしい。",               # hearsay らしい
    "扉は開いたそうだ。",               # hearsay そうだ
    "天気予報によると、明日は雨だ。",   # hearsay によると
    "太郎は来ると言われている。",       # hearsay と言われ
    "太郎は来るとのことだ。",           # hearsay とのこと
    "太郎は来るって。",                 # hearsay clause-final って
    "扉が開いたとの噂だ。",             # hearsay との噂 (known
                                        # main-grammar blind spot)
    "太郎は来るみたいだ。",             # speculation みたいだ
    "太郎は来るようだ。",               # speculation ようだ
    "太郎は来るっぽい。",               # speculation っぽい
    "太郎は来るかも。",                 # speculation かも
    "太郎は来るだろう。",               # speculation だろう
    "おそらく太郎は知っている。",       # speculation adverb
    "たぶん明日は雨だ。",               # speculation adverb
    "もしかすると太郎は来る。",         # speculation adverb
    "雨の恐れがある。",                 # speculation 恐れがある
    "私は海に行きたい。",               # wish たい
    "明日は晴れてほしい。",             # wish ほしい
    "彼女は平和を願った。",             # wish 願う
    "明日晴れるといいな。",             # wish といいな
    "雨が降ったら、家にいる。",         # conditional たら
    "雨が降れば、家にいる。",           # conditional れば
    "学生なら、割引がある。",           # conditional なら
    "雨が降ると、家にいる。",           # conditional と
    "物語では、竜は空を飛んだ。",       # fiction framing
    "小説では主人公は海を渡った。",     # fiction framing
    "夢の中で彼は空を飛んだ。",         # dream framing
    "「扉は開いた」と先生は言った。",   # quote + speech
    "扉は開かなかった。",               # negation as positive
    "猫は動物ではない。",               # negation as positive
    "扉は開いたか。",                   # question
    "太郎は来なくはない。",             # double negation
    "太郎は来ない人を待った。",         # embedded negation
    "太郎はまるで嵐のように走った。",   # figurative
    "扉を開けてください。",             # imperative
])
def test_asserted_claim_with_held_cue_fails(text):
    report = validate_independent(text, _crafted(text))
    assert report.decision == FAIL, report.to_dict()
    assert _held(report).status == FAIL


@pytest.mark.parametrize("text", [
    "扉は開かなかったらしい。",   # hearsay over negated content
    "物語では、竜は空を飛ばなかった。",  # fiction over negated
    "雨が降ったら、家にいなかった。",    # conditional as negated
])
def test_negated_claim_with_held_cue_fails(text):
    crafted = _crafted(text, claim_type=NegatedClaim, polarity=-1)
    report = validate_independent(text, crafted)
    assert report.decision == FAIL, report.to_dict()
    assert _held(report).status == FAIL


def test_negated_claim_without_negation_fails():
    text = "扉は開いた。"
    crafted = _crafted(text, claim_type=NegatedClaim, polarity=-1)
    assert _held(validate_independent(text, crafted)).status == FAIL


def test_reported_claim_without_hearsay_cue_fails():
    text = "扉は開いた。"
    crafted = _crafted(text, claim_type=ReportedClaim,
                       modality="reported")
    assert _held(validate_independent(text, crafted)).status == FAIL


def test_conditional_claim_without_condition_cue_fails():
    text = "扉は開いた。"
    crafted = _crafted(text, claim_type=ConditionalClaim,
                       modality="conditional", polarity=0)
    assert _held(validate_independent(text, crafted)).status == FAIL


def test_conditional_wish_idiom_is_not_plain_conditional():
    text = "明日晴れたらいいな。"
    crafted = _crafted(text, claim_type=ConditionalClaim,
                       modality="conditional", polarity=0)
    assert _held(validate_independent(text, crafted)).status == FAIL


# -- Adversarial: trimmed framing --------------------------------------------

@pytest.mark.parametrize("text,span_text", [
    # Fiction/hearsay/conditional prefix dropped from the span,
    # evidence id recomputed for the trimmed span.
    ("物語では、竜は空を飛んだ。", "竜は空を飛んだ"),
    ("天気予報によると、明日は雨だ。", "明日は雨だ"),
    ("雨が降ったら、家にいる。", "家にいる"),
    # Held cue glued to the span end dropped from the span.
    ("扉は開いたらしい。", "扉は開いた"),
    ("太郎は来るみたいだ。", "太郎は来る"),
    ("「扉は開いた」と先生は言った。", "扉は開いた"),
])
def test_trimmed_framing_still_fails(text, span_text):
    crafted = _crafted(text, span_text=span_text)
    report = validate_independent(text, crafted)
    assert report.decision == FAIL, report.to_dict()
    assert _held(report).status == FAIL


# -- Adversarial: fields, ids, kind/modality ---------------------------------

def test_subject_not_in_span_fails():
    text = "猫は動物だ。"
    crafted = _crafted(text, subject="犬", predicate="動物だ")
    report = validate_independent(text, crafted)
    assert report.decision == FAIL
    assert report.check("independent_span_fields").status == FAIL


def test_predicate_not_in_span_fails():
    text = "猫は動物だ。"
    crafted = _crafted(text, subject="猫", predicate="走った")
    report = validate_independent(text, crafted)
    assert report.check("independent_span_fields").status == FAIL


def test_wrong_evidence_id_fails():
    text = "猫は動物だ。"
    crafted = _crafted(text, subject="猫",
                       evidence_id="ev:0000000000000000")
    report = validate_independent(text, crafted)
    assert report.decision == FAIL
    assert report.check("independent_evidence_id").status == FAIL


def test_span_text_mismatch_fails():
    text = "猫は動物だ。"
    claim = AssertedClaim(
        span=SourceSpan(0, 4, "犬は動物"),
        evidence_id=_evidence_id(text, 0, 4), subject="犬")
    crafted = HaruLanguageResult(
        language_id="haru-language-v1", source_text=text,
        claims=(claim,))
    report = validate_independent(text, crafted)
    assert report.check("independent_span_fields").status == FAIL


@pytest.mark.parametrize("fields", [
    {"modality": "reported"},                    # asserted/reported
    {"modality": "conditional"},
    {"polarity": -1},                            # asserted negative
    {"polarity": 0},
    {"kind": "reported"},                        # kind vs type
    {"kind": "fact"},                            # unknown kind
])
def test_kind_modality_mismatch_fails(fields):
    text = "猫は動物だ。"
    crafted = _crafted(text, subject="猫", **fields)
    report = validate_independent(text, crafted)
    assert report.decision == FAIL, report.to_dict()
    assert report.check(
        "independent_kind_modality").status == FAIL


def test_reported_type_with_asserted_modality_fails():
    text = "天気予報によると、明日は雨だ。"
    crafted = _crafted(text, claim_type=ReportedClaim,
                       modality="asserted")
    report = validate_independent(text, crafted)
    assert report.check(
        "independent_kind_modality").status == FAIL


# -- UNVERIFIED / HOLD semantics ----------------------------------------------

def test_unverifiable_input_is_unverified_not_pass():
    assert validate_independent(None, None).decision == UNVERIFIED
    assert validate_independent("猫は動物だ。", None).decision \
        == UNVERIFIED
    assert validate_independent(None, analyze("猫は動物だ。")) \
        .decision == UNVERIFIED


def test_uncertain_without_recognised_cue_is_unverified():
    text = "扉は開いた。"
    crafted = _crafted(text, claim_type=UncertainClaim,
                       modality="uncertain", polarity=0,
                       reason="modality")
    report = validate_independent(text, crafted)
    assert report.decision == UNVERIFIED
    assert _held(report).status == UNVERIFIED


def test_claimless_and_unknown_are_hold():
    assert validate_independent("", analyze("")).decision == HOLD
    text = "あ。"
    crafted = _crafted(text, claim_type=Unknown, modality="held",
                       polarity=0, reason="unparseable")
    crafted = replace(crafted, unknowns=crafted.claims)
    assert validate_independent(text, crafted).decision == HOLD


def test_ambiguous_hearsay_is_hold_not_pass():
    text = "扉は開いたらしい。"
    report = validate_independent(text, analyze(text))
    assert report.decision == HOLD
    assert report.counts[FAIL] == 0


# -- Gate wiring ---------------------------------------------------------------

def test_gate_clean_pass_includes_independent_check():
    text = "猫は動物だ。"
    report = validate_language_result(text, analyze(text))
    assert report.decision == PASS
    check = report.check("independent_checker")
    assert check is not None and check.status == PASS
    # Existing NA accounting unchanged: proposals + references.
    assert report.counts[NA] == 2
    assert report.counts[PASS] == report.counts["applicable"]


def test_gate_blocks_common_cause_blind_spot():
    # との噂だ: the main grammar asserts this (known missed
    # hearsay cue, see learning-proposal tests), so gate
    # recomputation agrees with the producer.  The independent
    # checker must be what blocks admission.
    text = "扉が開いたとの噂だ。"
    result = analyze(text)
    assert [c.kind for c in result.claims] == ["asserted"]
    report = validate_language_result(text, result)
    assert report.decision == FAIL
    assert report.check("recomputation").status == PASS
    assert report.check("independent_checker").status == FAIL
    memory = HaruMemory()
    admission = admit_to_memory(memory, text, source_id="X")
    assert admission.decision == FAIL
    assert not admission.admitted
    assert memory.stats()["records"] == 0


def test_gate_adversarial_asserted_hearsay_fails_independent():
    text = "天気予報によると、明日は雨らしい。"
    report = validate_language_result(text, _crafted(text))
    assert report.decision == FAIL
    assert report.check("independent_checker").status == FAIL


# -- Opinion / evaluative predicates (independent lexicon) ---------------------

@pytest.mark.parametrize("text", [
    "この店は人気だ。",
    "この映画は話題の作品だ。",
    "この町は魅力がある。",
    "新人は期待できる。",
    "この店はおすすめだ。",
    "会議は重要だ。",
    "この道具は本当に使える。",
    "彼は行くべきだ。",
    "補正することが必要になる。",
    "爆発したというニュースだ。",
    "同じ状況を作るのだということです。",
    "このままでは町が支配されてしまう。",
])
def test_crafted_asserted_opinion_or_report_fails(text):
    # As if a blind-spotted producer asserted an evaluative /
    # normative / reported predicate: the separate checker
    # must fail it on its own lexicon.
    report = validate_independent(text, _crafted(text))
    assert _held(report).status == FAIL, report.to_dict()


@pytest.mark.parametrize("text", [
    # Measured / subject-phrase / event predicates stay plain.
    "人気投票の結果は田中が1位だ。",
    "注目度は前年の3倍だ。",
    "重要な会議は明日開かれる。",
    "おすすめの店は駅前だ。",
    "その発言は一躍話題となった。",
    "彼女の投稿は注目を浴びている。",
    "この券は明日使える。",
    "気温は最高35度だ。",
    "彼は意見を聞いた。",
])
def test_factual_predicate_guards_pass_independent(text):
    report = validate_independent(text, analyze(text))
    # Held-cue check passes; overall decision may HOLD on an
    # unresolved pronoun reference, which is not this check.
    assert _held(report).status == PASS, report.to_dict()
    assert report.counts[FAIL] == 0, report.to_dict()
