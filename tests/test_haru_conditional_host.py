"""Conditional-host morphology in both grammars.

Root cause of the last domain-eval false pass
(金利が上がれば株価は下がる): both the language layer and
the independent checker rejected a conditional cue whose
preceding kana looked like a particle (はがをにへとでも),
but that kana is often the verb stem itself (上が + れば).
The other domain conditionals hosted on kanji (悪化すれば /
違反すれば / 降れば / 沸騰すれば), so they worked.  Two
more host shapes were missing entirely: the godan ば-form
is e-row + ば, not literal れば (行けば/読めば), and the
む/ぶ/ぬ たら-form is んだら (読んだら).

Fix, implemented independently in haru_language and
haru_independent: match host morphology (stem + e-row + ば,
たら, んだら, なら/ならば, quotative-aware と), mask lexical
lookalikes (たらこ/さよなら/はたらく/あたらしい), and
validate the consequent shape (たらを/奈良に are nouns).

Temporal choice: たら/だら/と with an explicit past-time
anchor in the antecedent and a past consequent is the
realised temporal reading and stays asserted
(昨日行ったら店が閉まっていた).  Unanchored discovery
(扉を開けたら猫がいた) stays conditional -- cue grammar
cannot separate it from hypothetical -- and counterfactual
tails (昨日行ったら会えたのに) stay held even with an
anchor.  Quotative と before a report verb (と発表した)
is not a conditional; a consequent noun (押すと発表が
始まる) still is.
"""

import hashlib

import pytest

from fire_ocean.haru_independent import validate_independent
from fire_ocean.haru_language import analyze, condition_cue_in
from fire_ocean.haru_types import (
    AssertedClaim,
    HaruLanguageResult,
    SourceSpan,
)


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


def _kinds(text):
    return [c.kind for c in analyze(text).claims]


# -- ば-form: godan e-row, ichidan, suru, kuru, adjective ------

@pytest.mark.parametrize("text", [
    "金利が上がれば株価は下がる。",    # godan -garu stem が
    "株価が下がれば買う。",            # godan -garu
    "あがれば下がる。",                # kana stem が
    "駅に行けばバスがある。",          # godan く -> けば
    "本を読めば分かる。",              # godan む -> めば
    "話せば分かる。",                  # godan す -> せば
    "買えば安い。",                    # godan う -> えば
    "待てば来る。",                    # godan つ -> てば
    "死ねば終わる。",                  # godan ぬ -> ねば
    "遊べば疲れる。",                  # godan ぶ -> べば
    "泳げば涼しい。",                  # godan ぐ -> げば
    "帰れば休める。",                  # godan る -> れば
    "利益が増えれば配当も増える。",    # ichidan 増える
    "映画を見れば泣く。",              # ichidan 見る
    "野菜を食べれば健康だ。",          # ichidan 食べる
    "勉強すれば合格する。",            # suru
    "学生になれば割引がある。",        # なる
    "彼が来れば始める。",              # kuru
    "高ければ買わない。",              # i-adjective ければ
    "雨が降らなければ試合がある。",    # negative なければ
    "とれば分かる。",                  # kana stem と (取る)
    "でれば分かる。",                  # kana stem で (出る)
    "にれば分かる。",                  # kana stem に (似る)
    "はれば分かる。",                  # kana stem は (張る)
    "もれば分かる。",                  # kana stem も (盛る)
])
def test_ba_form_conditional_both_grammars(text):
    assert _kinds(text) == ["conditional"], text
    assert condition_cue_in(text.rstrip("。")) is not None
    # The independent checker sees it too: asserting the whole
    # span as plain fact FAILs.
    report = validate_independent(text, _crafted(text))
    assert report.decision == "FAIL", report.to_dict()
    assert "conditional" in _held(report).reason
    # And the real conditional claim passes the checker.
    assert validate_independent(
        text, analyze(text)).counts["FAIL"] == 0


def test_agareba_condition_and_consequent_retained():
    claim = analyze("金利が上がれば株価は下がる。").claims[0]
    assert claim.kind == "conditional"
    assert claim.condition == "金利が上がれば"
    assert claim.consequent == "株価は下がる"


# -- たら / だら / なら / ならば / と ---------------------------

@pytest.mark.parametrize("text", [
    "値段が下がったら買う。",          # たら, godan past
    "彼が来たら始める。",              # たら, kuru
    "映画を見たら泣く。",              # たら, ichidan
    "でたら分かる。",                  # たら, kana stem で
    "にたら分かる。",                  # たら, kana stem に
    "本を読んだら返して。",            # だら, む godan
    "水を飲んだら落ち着く。",          # だら, む godan
    "学生なら割引がある。",            # なら, noun host
    "行くなら連絡して。",              # なら, verb host
    "高いなら買わない。",              # なら, adjective host
    "ももなら食べる。",                # なら, kana noun host も
    "学生ならば割引がある。",          # ならば
    "雨が降ると家にいる。",            # と, verb host
    "ボタンを押すと音が鳴る。",        # と, suru host
    "高いと買わない。",                # と, adjective host
    "学生だと割引がある。",            # と, copula host
    "ボタンを押すと発表が始まる。",    # と, noun consequent
])
def test_other_conditional_hosts_both_grammars(text):
    assert _kinds(text) == ["conditional"], text
    report = validate_independent(text, _crafted(text))
    assert report.decision == "FAIL", report.to_dict()
    assert "conditional" in _held(report).reason
    assert validate_independent(
        text, analyze(text)).counts["FAIL"] == 0


# -- Quotative と is not conditional ----------------------------

@pytest.mark.parametrize("text", [
    "会社は増益すると発表した。",
    "会社は増益だと発表した。",
    "彼は来ると発表した。",
    "彼は来ると述べた。",
    "彼は来ると主張した。",
    "彼は来ると言った。",
    "明日は雨だとの噂だ。",    # との噂: hearsay nominal
    "明日は雪だとの話だ。",    # との話: hearsay nominal
])
def test_quotative_to_not_conditional(text):
    assert "conditional" not in _kinds(text), text
    assert condition_cue_in(text.rstrip("。")) is None
    report = validate_independent(text, _crafted(text))
    # と述べた/と言った may FAIL as hearsay; never as conditional.
    assert "conditional cue" not in _held(report).reason


def test_trimmed_quotative_content_still_fails():
    # Dropping と発表した does not make the reported content a
    # plain fact.
    text = "会社は増益すると発表した。"
    report = validate_independent(
        text, _crafted(text, span_text="会社は増益する"))
    assert report.decision == "FAIL", report.to_dict()


# -- Factual past / temporal ------------------------------------

@pytest.mark.parametrize("text", [
    "金利は上がった。",                    # plain past fact
    "昨日行ったら店が閉まっていた。",      # anchored temporal
    "昨日扉を開けると猫がいた。",          # anchored と temporal
    "今朝起きたら雨が降っていた。",        # anchored, past state
])
def test_factual_past_and_anchored_temporal_asserted(text):
    assert _kinds(text) == ["asserted"], text
    assert condition_cue_in(text.rstrip("。")) is None
    report = validate_independent(text, analyze(text))
    assert report.counts["FAIL"] == 0, report.to_dict()


@pytest.mark.parametrize("text", [
    "昨日行ったら会えたのに。",        # counterfactual tail
    "扉を開けたら、猫がいた。",        # unanchored discovery
    "扉を開けると猫がいた。",          # unanchored と discovery
    "雨が降ったら、家にいなかった。",  # hypothetical past
])
def test_unanchored_or_counterfactual_stays_conditional(text):
    assert _kinds(text) == ["conditional"], text
    report = validate_independent(text, _crafted(text))
    assert report.decision == "FAIL", report.to_dict()
    assert "conditional" in _held(report).reason


# -- Lexical lookalikes stay plain ------------------------------

@pytest.mark.parametrize("text", [
    "太郎はたらこを食べた。",      # たらこ, not たら
    "太郎はさよならを言った。",    # さよなら, not なら
    "彼ははたらく。",              # 働く in kana
    "くだらない話だ。",            # くだらない, not だら
    "奈良に行く。",                # 奈良, not なら
    "彼はてばを食べた。",          # 手羽 in kana, not てば
    "言葉は大事だ。",              # 言葉, not ば-form
    "彼はそばを食べた。",          # そば, not ば-form
    "市場は開いている。",          # 市場, not ば-form
    "彼はピアノをならった。",      # 習った in kana, not なら
    "彼はたらを食べた。",          # たら (cod) + を
])
def test_lexical_lookalikes_not_conditional(text):
    assert "conditional" not in _kinds(text), text
    assert condition_cue_in(text.rstrip("。")) is None
    report = validate_independent(text, analyze(text))
    assert report.counts["FAIL"] == 0, report.to_dict()
    assert _held(report).status == "PASS"


def test_hatarakeba_still_conditional():
    # Masking はたら (働く) must not hide はたらけば.
    assert _kinds("彼ははたらけば稼げる。") == ["conditional"]


# -- Trimmed framing --------------------------------------------

@pytest.mark.parametrize("text,span_text", [
    # Conditional prefix clause dropped from the span.
    ("金利が上がれば、株価は下がる。", "株価は下がる"),
    ("駅に行けば、バスがある。", "バスがある"),
    ("本を読んだら、返してほしい。", "返してほしい"),
    # Conditional cue glued to the span end dropped.
    ("金利が上がれば株価は下がる。", "金利が上が"),
    ("駅に行けばバスがある。", "駅に行"),
    ("本を読んだら返して。", "本を読ん"),
    ("学生なら割引がある。", "学生"),
])
def test_trimmed_conditional_framing_still_fails(text, span_text):
    report = validate_independent(
        text, _crafted(text, span_text=span_text))
    assert report.decision == "FAIL", report.to_dict()
    assert _held(report).status == "FAIL"
