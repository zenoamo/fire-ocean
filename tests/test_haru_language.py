"""HARU language layer (new implementation, 2026-12-14).

All example sentences here were invented for these tests.
They check the layer's contracts -- held claim types, refused
causation, unresolved references, exact spans, determinism --
not Japanese understanding, which this cue grammar does not
claim.
"""

import json

import pytest

from fire_ocean.haru_language import HARU_LANGUAGE_ID, analyze
from fire_ocean.haru_types import (
    AssertedClaim,
    ConditionalClaim,
    NegatedClaim,
    ReportedClaim,
    UncertainClaim,
    Unknown,
)


def kinds(result):
    return [c.kind for c in result.claims]


# --- asserted ---------------------------------------------------------------

def test_asserted_nominal_predicate():
    result = analyze("猫は動物だ。")
    assert kinds(result) == ["asserted"]
    claim = result.claims[0]
    assert isinstance(claim, AssertedClaim)
    assert claim.subject == "猫"
    assert claim.object == "動物"
    assert claim.polarity == 1


def test_asserted_verbal_with_object():
    result = analyze("鳥が空を飛んだ。")
    claim = result.claims[0]
    assert claim.kind == "asserted"
    assert claim.subject == "鳥"
    assert claim.object == "空"
    assert claim.predicate == "飛んだ"


def test_shortest_subject_split_wins():
    result = analyze("兄は弟が作った模型を見た。")
    assert result.claims[0].subject == "兄"


def test_omitted_subject_is_not_invented():
    result = analyze("扉を開けた。")
    claim = result.claims[0]
    assert claim.kind == "asserted"
    assert claim.subject is None
    assert claim.object == "扉"


# --- held claim types --------------------------------------------------------

def test_negation_is_negated_not_asserted():
    result = analyze("扉は開かなかった。")
    claim = result.claims[0]
    assert isinstance(claim, NegatedClaim)
    assert claim.polarity == -1
    assert "なかった" in claim.cues


def test_double_negation_is_held_unresolved():
    result = analyze("彼は来なくはない。")
    claim = result.claims[0]
    assert isinstance(claim, UncertainClaim)
    assert claim.reason == "double_negation"
    assert claim.polarity == 0


def test_condition_retains_consequent():
    result = analyze("雨が降ったら、家にいる。")
    claim = result.claims[0]
    assert isinstance(claim, ConditionalClaim)
    assert claim.condition == "雨が降ったら"
    assert claim.consequent == "家にいる"
    assert claim.polarity == 0
    assert [p.relation for p in result.relation_proposals] == [
        "under_condition"]


def test_hearsay_is_reported_with_source_hint():
    result = analyze("天気予報によると、明日は雨だ。")
    claim = result.claims[0]
    assert isinstance(claim, ReportedClaim)
    assert claim.source_hint == "天気予報"
    assert "明日" in claim.time_words
    assert [p.relation for p in result.relation_proposals] == ["reports"]


def test_rashii_keeps_ambiguity():
    result = analyze("明日は雨らしい。")
    assert kinds(result) == ["reported"]
    assert len(result.ambiguous) == 1
    assert len(result.ambiguous[0].candidates) == 2


def test_modality_is_uncertain_without_probability():
    result = analyze("彼は来るかもしれない。")
    claim = result.claims[0]
    assert isinstance(claim, UncertainClaim)
    assert claim.reason == "modality"
    assert "epistemic_probability" not in claim.to_dict()


@pytest.mark.parametrize("text", [
    "おそらく彼は知っている。",
    "たぶん明日は雨だ。",
    "もしかすると彼は来る。",
    "きっと彼女は合格する。",
])
def test_speculation_adverb_is_uncertain(text):
    # Clause-wide speculation adverbs need no clause-final
    # modality marker to hold the claim.
    result = analyze(text)
    # もしかすると carries the conditional と surface and is
    # held as conditional; either way it is never asserted.
    assert kinds(result) in (["uncertain"], ["conditional"])


def test_question_is_held():
    result = analyze("彼女は学生ですか？")
    claim = result.claims[0]
    assert claim.kind == "uncertain"
    assert claim.reason == "question"


def test_wish_is_held():
    result = analyze("私は海に行きたい。")
    claim = result.claims[0]
    assert claim.kind == "uncertain"
    assert claim.reason == "wish"


def test_fragment_is_unknown_and_retained():
    result = analyze("あの山")
    assert kinds(result) == ["unknown"]
    assert isinstance(result.claims[0], Unknown)
    assert result.unknowns[0].span.text == "あの山"


# --- opinion / evaluative predicates -----------------------------------------

@pytest.mark.parametrize("text", [
    "この店は人気だ。",          # popularity as predicate head
    "この映画は話題の作品だ。",
    "この町は魅力がある。",
    "新人は期待できる。",
    "この店はおすすめだ。",      # recommendation
    "会議は重要だ。",            # importance judgement
    "この道具は便利だ。",        # utility judgement
    "この道具は本当に使える。",  # degree-marked usability
    "彼は行くべきだ。",          # normative
    "補正することが必要になる。",  # general necessity
    "この歌は最高だ。",
    "結果は残念だった。",
])
def test_opinion_predicate_is_held(text):
    result = analyze(text)
    assert "asserted" not in kinds(result)
    assert any(isinstance(c, UncertainClaim)
               and c.reason == "opinion" for c in result.claims)


@pytest.mark.parametrize("text", [
    # Evaluative noun inside the subject phrase / measured
    # predicate / event predicate: factual main predicate.
    "人気投票の結果は田中が1位だ。",
    "注目度は前年の3倍だ。",
    "重要な会議は明日開かれる。",
    "おすすめの店は駅前だ。",
    "その発言は一躍話題となった。",
    "彼女の投稿は注目を浴びている。",
    "この券は明日使える。",      # bare capability, no degree
    "気温は最高35度だ。",        # measured superlative
    "必要な日焼け止めの量は16グラムだ。",
    "彼は意見を聞いた。",        # opinion as object, factual event
    "東京・大阪を結ぶ路線が開通した。",
])
def test_factual_predicate_with_evaluative_word_asserted(text):
    assert kinds(analyze(text)) == ["asserted"]


@pytest.mark.parametrize("text", [
    "爆発したというニュースだ。",
    "合意したという報道です。",
    "同じ状況を作るのだということです。",
])
def test_reported_nominal_predicate_is_reported(text):
    result = analyze(text)
    assert kinds(result) == ["reported"]
    assert isinstance(result.claims[0], ReportedClaim)


def test_reported_event_noun_stays_asserted():
    # という騒ぎがあった asserts a commotion occurred.
    assert "asserted" in kinds(analyze("煙が出たという騒ぎがあった。"))


def test_projection_frame_is_uncertain():
    result = analyze("このままでは町が支配されてしまう。")
    assert kinds(result) == ["uncertain"]
    assert result.claims[0].reason == "modality"


def test_headline_and_caption_fragments_not_asserted():
    headline = analyze("若き写真家たちの写真展がスタート・現場の裏側を伝える！")
    assert "asserted" not in kinds(headline)
    caption = analyze("感極まって涙するファンの姿も。")
    assert "asserted" not in kinds(caption)


# --- relations ---------------------------------------------------------------

def test_causal_connective_is_refused():
    result = analyze("雨が降った。だから家にいた。")
    assert [p.relation for p in result.relation_proposals] == [
        "cause_refused"]
    proposal = result.relation_proposals[0]
    assert proposal.status == "PROPOSED"
    assert proposal.executed is False
    assert result.causal_claim is False


def test_node_connective_is_refused():
    result = analyze("雨が降ったので、家にいた。")
    assert "cause_refused" in [p.relation
                                for p in result.relation_proposals]


def test_temporal_sequence_proposal():
    result = analyze("彼は朝ごはんを食べた。その後、学校へ行った。")
    assert "temporally_after" in [p.relation
                                   for p in result.relation_proposals]


# --- references --------------------------------------------------------------

def test_pronoun_stays_unresolved_with_single_candidate():
    result = analyze("猫が庭にいた。それは大きかった。")
    refs = [r for r in result.unresolved_references
            if r.surface == "それ"]
    assert len(refs) == 1
    assert refs[0].candidates == ("猫",)
    assert refs[0].to_dict()["resolved"] is False
    # The pronoun is not promoted to a subject.
    assert result.claims[1].subject is None


def test_human_pronouns_unresolved():
    result = analyze("彼と彼女は友達だ。")
    surfaces = {r.surface for r in result.unresolved_references}
    assert {"彼", "彼女"} <= surfaces


# --- contracts ---------------------------------------------------------------

def test_contract_fields():
    result = analyze("猫は動物だ。雨が降った。だから家にいた。")
    assert result.language_id == HARU_LANGUAGE_ID == "haru-language-v1"
    assert result.discovered_rules == ()
    assert result.hypothesis_accepted is False
    assert result.causal_claim is False
    data = result.to_dict()
    assert data["discovered_rules"] == []
    assert data["hypothesis_accepted"] is False
    assert data["causal_claim"] is False
    for proposal in data["relation_proposals"]:
        assert proposal["status"] == "PROPOSED"
        assert proposal["executed"] is False


def test_no_observed_fact_is_produced():
    result = analyze("猫は動物だ。彼は来ない。雨らしい。")
    assert "observed" not in json.dumps(result.to_dict()).lower()
    assert all(c.kind != "observed_fact" for c in result.claims)


def test_spans_are_exact_substrings():
    text = "昨日、猫は庭で寝た。今日は雨かもしれない。"
    result = analyze(text)
    assert result.claims
    for claim in result.claims:
        assert text[claim.span.start:claim.span.end] == claim.span.text
        assert claim.evidence_id.startswith("ev:")
    assert "昨日" in result.claims[0].time_words


def test_determinism_and_source_order():
    text = "猫は動物だ。扉は開かなかった。明日は雨らしい。"
    first = analyze(text).to_dict()
    second = analyze(text).to_dict()
    assert first == second
    assert [c["kind"] for c in first["claims"]] == [
        "asserted", "negated", "reported"]
    json.dumps(first, ensure_ascii=False)  # JSON-serializable


def test_empty_input():
    for text in ("", "   ", "。"):
        result = analyze(text)
        assert result.claims == ()
        assert result.relation_proposals == ()
        assert result.causal_claim is False
