"""Failure-category fixes, motivated by invented examples only.

Each category below was identified from aggregate evaluation
counts; every sentence here is invented for this file.  No
sealed held-out material is used, quoted, or approximated.
Abstention (uncertain / conditional / reported) is preferred
over a confident literal assertion in every case.
"""

from fire_ocean.haru_gate import validate_language_result
from fire_ocean.haru_language import analyze
from fire_ocean.haru_reason import verify


def kinds(text):
    return [c.kind for c in analyze(text).claims]


def gate_decision(text):
    return validate_language_result(text, analyze(text)).decision


# --- 1. Metaphor / simile -----------------------------------------------

def test_simile_marude_is_held_figurative_not_asserted():
    claim = analyze("彼はまるで嵐のように走った。").claims[0]
    assert claim.kind == "uncertain"
    assert claim.reason == "figurative"
    assert "まるで" in claim.cues


def test_simile_no_youni_is_held_figurative():
    claim = analyze("彼女の声は鈴のように澄んでいた。").claims[0]
    assert claim.kind == "uncertain"
    assert claim.reason == "figurative"


def test_purpose_youni_is_not_figurative():
    # 行けるように練習した: purpose, not simile.  It may be
    # held for other reasons or asserted, but never labelled
    # figurative.
    for claim in analyze("彼は泳げるように練習した。").claims:
        assert getattr(claim, "reason", "") != "figurative"


def test_figurative_claim_does_not_support_literal_hypothesis():
    verdict = verify("彼は嵐のように走った。",
                     ["彼はまるで嵐のように走った。"] * 2)
    assert not verdict.accepted


# --- 2. Wish / modality scope across clauses ----------------------------

def test_wish_tai_before_adversative_is_wish_not_modality():
    # 読みたいが contains the substring みたい; it is a wish.
    result = analyze("本を読みたいが、時間がない。")
    assert result.claims[0].kind == "uncertain"
    assert result.claims[0].reason == "wish"
    assert result.claims[1].kind == "negated"


def test_wish_in_second_clause_does_not_hold_first():
    result = analyze("雨が降ったが、明日は晴れてほしい。")
    assert result.claims[0].kind == "asserted"
    assert result.claims[1].kind == "uncertain"
    assert result.claims[1].reason == "wish"


def test_wish_idiom_to_ii_na():
    claim = analyze("明日晴れるといいな。").claims[0]
    assert claim.kind == "uncertain"
    assert claim.reason == "wish"


def test_wish_idiom_tara_ii_na_not_plain_conditional():
    claim = analyze("明日晴れたらいいな。").claims[0]
    assert claim.kind == "uncertain"
    assert claim.reason == "wish"


def test_negau_is_wish():
    claim = analyze("彼女は平和を願った。").claims[0]
    assert claim.kind == "uncertain"
    assert claim.reason == "wish"


def test_adversative_ga_without_comma_splits_clauses():
    result = analyze("雨が降ったが明日は晴れた。")
    assert [c.kind for c in result.claims] == ["asserted", "asserted"]
    assert result.claims[1].subject == "明日"


# --- 3. Subject / predicate / object separation -------------------------

def test_relative_clause_object_head_noun():
    claim = analyze("太郎は昨日買った本を読んだ。").claims[0]
    assert claim.subject == "太郎"
    assert claim.object == "本"
    assert claim.predicate == "読んだ"


def test_relative_clause_object_with_embedded_subject():
    claim = analyze("先生は生徒が書いた作文を読んだ。").claims[0]
    assert claim.subject == "先生"
    assert claim.object == "作文"


def test_relative_clause_subject_head_noun():
    claim = analyze("生徒が書いた作文は面白かった。").claims[0]
    assert claim.subject == "作文"
    assert claim.predicate == "面白かった"


def test_plain_object_unchanged():
    claim = analyze("太郎は本を読んだ。").claims[0]
    assert claim.object == "本"
    claim = analyze("猫は小鳥を追いかけた。").claims[0]
    assert claim.object == "小鳥"


# --- 4. Time marking -----------------------------------------------------

def test_leading_time_clause_attaches_to_following_claim():
    result = analyze("昨日、扉は開いた。")
    assert len(result.claims) == 1
    claim = result.claims[0]
    assert claim.kind == "asserted"
    assert claim.subject == "扉"
    assert claim.time_words == ("昨日",)
    assert result.unknowns == ()
    assert gate_decision("昨日、扉は開いた。") == "PASS"


def test_leading_single_char_time_clause():
    result = analyze("朝、猫は庭にいた。")
    assert len(result.claims) == 1
    assert result.claims[0].subject == "猫"
    assert result.claims[0].time_words == ("朝",)


def test_leading_compound_time_clause():
    result = analyze("昨日の朝、扉は開いた。")
    assert len(result.claims) == 1
    assert "昨日" in result.claims[0].time_words


def test_time_like_names_not_mangled():
    assert analyze("朝日は昇った。").claims[0].subject == "朝日"
    assert analyze("夜空は暗かった。").claims[0].subject == "夜空"
    assert analyze("朝顔は咲いた。").claims[0].subject == "朝顔"


# --- 5. Quotation / fiction context -------------------------------------

def test_quote_with_intervening_speaker_is_reported():
    claim = analyze("「扉は開いた」と彼女は言った。").claims[0]
    assert claim.kind == "reported"


def test_quote_with_named_speaker_subject():
    claim = analyze("「扉は開いた」と先生は言った。").claims[0]
    assert claim.kind == "reported"
    assert claim.subject == "先生"


def test_fiction_framing_clause_held():
    result = analyze("物語では、竜は空を飛んだ。")
    assert len(result.claims) == 1
    claim = result.claims[0]
    assert claim.kind == "uncertain"
    assert claim.reason == "fiction_context"
    assert claim.subject == "竜"


def test_fiction_framing_prefix_without_comma():
    claim = analyze("小説では主人公は海を渡った。").claims[0]
    assert claim.kind == "uncertain"
    assert claim.reason == "fiction_context"
    assert claim.subject == "主人公"


def test_dream_framing_held():
    claim = analyze("夢の中で彼は空を飛んだ。").claims[0]
    assert claim.kind == "uncertain"
    assert claim.reason == "fiction_context"


def test_fiction_claim_does_not_support_real_hypothesis():
    verdict = verify("竜は空を飛んだ。",
                     ["物語では、竜は空を飛んだ。"] * 2)
    assert not verdict.accepted


# --- 6. Conditional scene ------------------------------------------------

def test_to_conditional_is_held_not_asserted():
    result = analyze("雨が降ると、家にいる。")
    assert [c.kind for c in result.claims] == ["conditional"]


def test_to_conditional_without_comma_is_held():
    result = analyze("扉を開けると猫がいた。")
    assert [c.kind for c in result.claims] == ["conditional"]
    result = analyze("本を読むと眠くなる。")
    assert [c.kind for c in result.claims] == ["conditional"]


def test_quotative_to_is_not_conditional_split():
    assert kinds("彼は来ると言った。") == ["reported"]
    assert kinds("天気予報によると、明日は雨だ。") == ["reported"]


def test_tara_scene_stays_conditional():
    # Discovery reading (扉を開けたら猫がいた) cannot be told
    # apart from hypothetical with cue grammar; held is safe.
    result = analyze("扉を開けたら、猫がいた。")
    assert [c.kind for c in result.claims] == ["conditional"]


# --- 7. Causal absorption -------------------------------------------------

def test_kara_clause_tail_proposes_cause_refused():
    result = analyze("風が強かったから、窓を閉めた。")
    proposals = [p for p in result.relation_proposals
                 if p.relation == "cause_refused"]
    assert len(proposals) == 1
    assert proposals[0].cue == "から"
    assert result.causal_claim is False


def test_tame_inside_single_clause_proposes_cause_refused():
    result = analyze("彼は病気のため休んだ。")
    proposals = [p for p in result.relation_proposals
                 if p.relation == "cause_refused"]
    assert len(proposals) == 1
    assert proposals[0].cue == "ため"


def test_tame_without_comma_proposes_cause_refused():
    result = analyze("雨のため試合は中止になった。")
    proposals = [p for p in result.relation_proposals
                 if p.relation == "cause_refused"]
    assert len(proposals) == 1


def test_origin_kara_is_not_causal():
    result = analyze("彼は東京から来た。")
    assert not [p for p in result.relation_proposals
                if p.relation == "cause_refused"]


def test_gate_passes_on_fixed_examples():
    for text in ("昨日、扉は開いた。",
                 "物語では、竜は空を飛んだ。",
                 "彼はまるで嵐のように走った。",
                 "風が強かったから、窓を閉めた。",
                 "彼は病気のため休んだ。",
                 "雨が降ると、家にいる。",
                 "明日晴れるといいな。"):
        assert gate_decision(text) in ("PASS", "HOLD"), text
