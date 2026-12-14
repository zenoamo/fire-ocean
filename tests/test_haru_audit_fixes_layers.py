"""Regression tests for the HARU layers 1-3 audit findings.

Invented sentences only.  Each test names the finding it pins:
no upgrading hearsay/speculation, no causal claim from temporal
order, no auto-resolved references, unknown independence never
counted as independent.
"""

from fire_ocean.haru_context import integrate
from fire_ocean.haru_language import analyze
from fire_ocean.haru_provenance import Observation, Provenance
from fire_ocean.haru_reason import (
    CONTRADICTS,
    INSUFFICIENT_EVIDENCE,
    OUT_OF_MODEL,
    SUPPORTS,
    verify,
)
from fire_ocean.haru_structure import (
    normalized_claim_key,
    organize,
    predicate_core,
)


def kinds(text):
    return [c.kind for c in analyze(text).claims]


def obs(text, source):
    return Observation(text, Provenance(source_id=source))


# --- P0-1: object is part of the matching key -------------------------------

def test_p0_1_different_object_never_supports():
    v = verify("太郎は本を読んだ。",
               [obs("太郎は新聞を読んだ。", "X"),
                obs("太郎は雑誌を読んだ。", "Y")])
    assert v.status == INSUFFICIENT_EVIDENCE
    assert v.accepted is False
    assert v.supporting_evidence_ids == ()


def test_p0_1_same_object_supports_and_accepts():
    v = verify("太郎は本を読んだ。",
               [obs("太郎は本を読んだ。", "X"),
                obs("太郎が本を読んだ。", "Y")])
    assert v.status == SUPPORTS
    assert v.accepted is True


def test_p0_1_unspecified_object_is_not_a_wildcard():
    # Documented None handling: a missing object matches only a
    # missing object; it never matches a specified one.
    v = verify("太郎は本を読んだ。", ["太郎は読んだ。"])
    assert v.status == INSUFFICIENT_EVIDENCE
    v2 = verify("太郎は読んだ。", ["太郎は本を読んだ。"])
    assert v2.status == INSUFFICIENT_EVIDENCE


def test_p0_1_duplicate_grouping_separates_objects():
    s = organize(analyze(
        "太郎は本を読んだ。太郎は新聞を読んだ。太郎は本を読んだ。"))
    assert len(s.duplicate_groups) == 1
    group = s.duplicate_groups[0]
    assert group.object == "本"
    assert len(group.evidence_ids) == 2
    assert group.independent_count == 1


def test_p0_1_no_contradiction_across_objects():
    ctx = integrate(["太郎は本を読んだ。", "太郎は新聞を読まなかった。"])
    assert ctx.contradictions == ()
    ctx2 = integrate(["太郎は本を読んだ。", "太郎は本を読まなかった。"])
    assert len(ctx2.contradictions) == 1
    assert ctx2.contradictions[0].object == "本"


def test_p0_1_nominal_object_still_matches_negation():
    # 猫は動物だ / 猫は動物ではない: the nominal content is the
    # core, so the object key must not split them.
    pos = analyze("猫は動物だ。").claims[0]
    neg = analyze("猫は動物ではない。").claims[0]
    assert normalized_claim_key(pos)[:3] == \
        normalized_claim_key(neg)[:3]
    ctx = integrate(["猫は動物だ。", "猫は動物ではない。"])
    assert len(ctx.contradictions) == 1


# --- P0-2: hearsay / speculation cues ---------------------------------------

def test_p0_2_hearsay_cues_are_reported():
    for text in ("太郎は来るって。", "彼は来るんだって。",
                 "彼は来るって言った。", "彼は来るとのことだ。",
                 "彼は来ると言われている。"):
        assert kinds(text) == ["reported"], text


def test_p0_2_speculation_cues_are_uncertain():
    for text in ("彼は来るみたいだ。", "彼は来るようだ。",
                 "彼は来るっぽい。", "彼は来るかも。",
                 "雨の恐れがある。"):
        assert kinds(text) == ["uncertain"], text


def test_p0_2_mitai_youda_keep_ambiguity():
    for text in ("彼は来るみたいだ。", "彼は来るようだ。"):
        result = analyze(text)
        assert result.claims[0].kind == "uncertain"
        assert result.ambiguous, text


def test_p0_2_te_form_is_not_hearsay():
    # 買ってきた: the って is a verb て-form, not hearsay.
    assert kinds("彼は本を買ってきた。") == ["asserted"]
    assert kinds("彼は学校へ行ってきた。") == ["asserted"]


def test_p0_2_new_hearsay_never_upgraded_in_verify():
    v = verify("太郎は来る。", ["太郎は来るって。"])
    assert v.status == INSUFFICIENT_EVIDENCE
    assert v.held_evidence_ids
    assert v.accepted is False
    v2 = verify("太郎は来る。", ["太郎は来るみたいだ。"])
    assert v2.status == INSUFFICIENT_EVIDENCE
    assert v2.accepted is False


# --- P1-1: negation scope ----------------------------------------------------

def test_p1_1_embedded_negation_is_held_not_negated():
    for text in ("太郎は来ない人を待った。",
                 "雨が降らないうちに帰った。",
                 "彼は行かないで寝た。"):
        claim = analyze(text).claims[0]
        assert claim.kind == "uncertain", text
        assert claim.reason == "embedded_negation", text


def test_p1_1_embedded_negation_is_not_counterevidence():
    v = verify("太郎は人を待った。", ["太郎は来ない人を待った。"])
    assert v.status != CONTRADICTS
    assert v.counterevidence_ids == ()


def test_p1_1_final_negation_still_negated():
    for text in ("扉は開かなかった。", "彼は来ない。",
                 "彼は来ないです。", "猫は動物ではない。"):
        claim = analyze(text).claims[0]
        assert claim.kind == "negated", text
        assert claim.polarity == -1, text


# --- P1-2: lexical ない -------------------------------------------------------

def test_p1_2_ni_chigainai_is_modality_not_negation():
    claim = analyze("彼は来るに違いない。").claims[0]
    assert claim.kind == "uncertain"
    assert claim.reason == "modality"


def test_p1_2_shikanai_is_held():
    claim = analyze("彼は行くしかない。").claims[0]
    assert claim.kind == "uncertain"


def test_p1_2_lexical_nai_adjectives_not_negated():
    for text in ("この道は危ない。", "水は少ない。",
                 "この道は危なかった。"):
        claim = analyze(text).claims[0]
        assert claim.kind == "asserted", text
        assert claim.polarity == 1, text
    # つまらない is lexical-ない (not negation) but evaluative:
    # held as opinion/uncertain, never negated.
    claim = analyze("映画はつまらない。").claims[0]
    assert claim.kind == "uncertain"
    assert claim.polarity == 0  # held, not negated (-1)


def test_p1_2_true_negation_of_lexical_adjective():
    claim = analyze("この道は危なくない。").claims[0]
    assert claim.kind == "negated"
    assert claim.polarity == -1
    # 危ない / 危なくない share a core, so they contradict.
    pos = analyze("この道は危ない。").claims[0]
    assert predicate_core(pos) == predicate_core(claim)
    ctx = integrate(["この道は危ない。", "この道は危なくない。"])
    assert len(ctx.contradictions) == 1


def test_p1_2_lexical_nai_does_not_break_verb_negation():
    for text in ("扉は開かない。", "彼は来ない。"):
        assert kinds(text) == ["negated"], text


# --- P1-3: multi-claim hypothesis --------------------------------------------

def test_p1_3_multi_claim_hypothesis_out_of_model():
    v = verify("扉は開いた。扉は開かなかった。", ["扉は開いた。"])
    assert v.status == OUT_OF_MODEL
    assert v.accepted is False
    assert v.causal_claim is False
    # The reason lists the claims instead of dropping them.
    path = " ".join(v.inference_path)
    assert "扉は開いた" in path and "扉は開かなかった" in path


def test_p1_3_single_claim_with_time_clause_still_works():
    v = verify("昨日、扉は開いた。", ["昨日、扉は開いた。"])
    assert v.status == SUPPORTS


# --- P1-4: verify respects time ----------------------------------------------

def test_p1_4_timed_evidence_does_not_decide_untimed_hypothesis():
    v = verify("扉は開いた。",
               ["昨日、扉は開いた。", "今日、扉は開かなかった。"])
    assert v.status == INSUFFICIENT_EVIDENCE
    assert v.counterevidence_ids == ()
    assert v.supporting_evidence_ids == ()
    assert v.held_evidence_ids
    assert v.accepted is False


def test_p1_4_timed_supports_do_not_accept_untimed_hypothesis():
    v = verify("扉は開いた。",
               [obs("昨日、扉は開いた。", "X"),
                obs("朝、扉は開いた。", "Y")])
    assert v.accepted is False
    assert v.independent_support_count == 0


def test_p1_4_same_time_supports_and_counter():
    v = verify("昨日、扉は開いた。",
               [obs("昨日、扉は開いた。", "X"),
                obs("昨日、扉が開いた。", "Y")])
    assert v.status == SUPPORTS
    assert v.accepted is True
    v2 = verify("昨日、扉は開いた。", ["昨日、扉は開かなかった。"])
    assert v2.status == CONTRADICTS
    # Different explicit time: held, never counterevidence.
    v3 = verify("昨日、扉は開いた。", ["今日、扉は開かなかった。"])
    assert v3.status == INSUFFICIENT_EVIDENCE
    assert v3.counterevidence_ids == ()


# --- P1-5: held-claim polarity and duplicate kind ----------------------------

def test_p1_5_reported_negation_carries_negative_polarity():
    claim = analyze("扉は開かなかったらしい。").claims[0]
    assert claim.kind == "reported"
    assert claim.polarity == -1
    pos = analyze("扉は開いたらしい。").claims[0]
    assert pos.polarity == 1


def test_p1_5_conditional_uncertain_polarity():
    cond = analyze("扉が開かなかったら、困る。").claims[0]
    assert cond.kind == "conditional"
    assert cond.polarity == -1
    unc = analyze("扉は開かないかもしれない。").claims[0]
    assert unc.kind == "uncertain"
    assert unc.polarity == -1


def test_p1_5_held_never_duplicates_asserted():
    s = organize(analyze("扉は開いた。扉は開かなかったらしい。"))
    assert s.duplicate_groups == ()
    s2 = organize(analyze("扉は開いた。扉は開いたらしい。"))
    assert s2.duplicate_groups == ()
    # Same-kind held duplicates do group, still not independent.
    s3 = organize(analyze(
        "扉は開かなかったらしい。扉は開かなかったらしい。"))
    assert len(s3.duplicate_groups) == 1
    assert s3.duplicate_groups[0].kind == "reported"
    assert s3.duplicate_groups[0].polarity == -1
    assert s3.duplicate_groups[0].independent_count == 1


# --- P1-6: subject time-word stripping ---------------------------------------

def test_p1_6_single_char_time_words_not_stripped_from_names():
    for text, subject in (("朝日は昇った。", "朝日"),
                          ("朝顔は咲いた。", "朝顔"),
                          ("夜空は暗い。", "夜空"),
                          ("昼間は暑い。", "昼間")):
        assert analyze(text).claims[0].subject == subject, text


def test_p1_6_no_false_contradiction_from_stripped_names():
    ctx = integrate(["朝日は昇った。", "日は昇らなかった。"])
    assert ctx.contradictions == ()


def test_p1_6_multi_char_time_word_still_separated():
    claim = analyze("昨日扉は開いた。").claims[0]
    assert claim.subject == "扉"
    assert "昨日" in claim.time_words
    claim2 = analyze("扉は昨日開いた。").claims[0]
    assert claim2.subject == "扉"
    assert predicate_core(claim2) == "開"


# --- P1-7: causal markers ------------------------------------------------------

def test_p1_7_causal_markers_out_of_model():
    for text in ("中止は雨によるものだ。", "中止は雨によって決まった。",
                  "中止は雨のためだ。", "成功は努力のおかげで得た。",
                  "失敗は雨のせいで起きた。"):
        v = verify(text, ["雨が降った。"])
        assert v.status == OUT_OF_MODEL, text
        assert v.causal_claim is False, text
        assert v.accepted is False, text


def test_p1_7_origin_kara_is_not_causal():
    v = verify("彼は東京から来た。", ["彼は東京から来た。"])
    assert v.status != OUT_OF_MODEL
    v2 = verify("太郎は東京から来た。", ["太郎は東京から来た。"])
    assert v2.status == SUPPORTS


def test_p1_7_reason_kara_is_causal():
    v = verify("雨が降ったから家にいた。", ["雨が降った。"])
    assert v.status == OUT_OF_MODEL
    v2 = verify("雨が降るから、家にいる。", ["雨が降る。"])
    assert v2.status == OUT_OF_MODEL


# --- P2 safe fixes --------------------------------------------------------------

def test_p2_question_imperative_classical_negation_held():
    q = analyze("誰が来た。").claims[0]
    assert q.kind == "uncertain" and q.reason == "question"
    q2 = analyze("彼は来るかな。").claims[0]
    assert q2.kind == "uncertain" and q2.reason == "question"
    imp = analyze("扉を開けてください。").claims[0]
    assert imp.kind == "uncertain" and imp.reason == "imperative"
    for text in ("彼は知らぬ。", "彼は行くまい。"):
        claim = analyze(text).claims[0]
        assert claim.kind == "negated", text
        assert claim.polarity == -1, text


def test_p2_condition_cue_false_positives():
    assert kinds("彼はたらこを食べた。") == ["asserted"]
    assert kinds("彼はさよならを言った。") == ["asserted"]
    # True conditions still held.
    assert kinds("雨が降ったら、家にいる。") == ["conditional"]
    assert kinds("学生なら、割引がある。") == ["conditional"]


def test_p2_pronoun_substring_false_positives():
    assert analyze("彼岸は遠い。").unresolved_references == ()
    assert analyze("それぞれは違う。").unresolved_references == ()
    # Standalone pronouns still unresolved, never resolved.
    refs = analyze("彼は来た。").unresolved_references
    assert [r.surface for r in refs] == ["彼"]
    assert refs[0].to_dict()["resolved"] is False


def test_p2_predicate_core_aketa_is_ake():
    claim = analyze("扉を開けた。").claims[0]
    assert predicate_core(claim) == "開け"


def test_p2_unknown_observations_in_verdict_trace():
    v = verify("扉は開いた。", ["あの山", "扉は開いた。"])
    assert v.status == SUPPORTS
    assert v.unknown_evidence_ids
    assert any("unknown" in step for step in v.inference_path)
    data = v.to_dict()
    assert data["unknown_evidence_ids"] == \
        list(v.unknown_evidence_ids)


def test_p2_indefinite_mo_is_not_a_question():
    # 誰も来なかった is a negated assertion, not a question.
    claim = analyze("誰も来なかった。").claims[0]
    assert claim.kind == "negated"
    assert kinds("いつも彼は来る。") == ["asserted"]


def test_p1_6_time_modifier_of_subject_kept():
    assert analyze("昨日の扉は開いた。").claims[0].subject == \
        "昨日の扉"
    assert analyze("朝に扉は開いた。").claims[0].subject == "扉"


def test_p0_2_comitative_to_is_not_hearsay():
    # 知らない人と話した: talked with a person; the embedded
    # negation holds the clause, it is not reported speech.
    claim = analyze("彼は知らない人と話した。").claims[0]
    assert claim.kind == "uncertain"
    assert claim.reason == "embedded_negation"
    assert kinds("彼は来ると言った。") == ["reported"]


# --- CodeQL py/redos: negation-trailing suffix scan -------------------------
# The old ^(?:...|から|か|ら|...)*$ regex backtracked exponentially
# on から repeated (から = か+ら ambiguity): 24 repeats took >7s
# via analyze() on untrusted text.  The position-DP replacement
# must accept exactly the same language in polynomial time.

def test_redos_negation_trailing_language_unchanged():
    from fire_ocean.haru_language import _is_negation_trailing
    for accepted in ("", "から", "かから", "って言った",
                     "って言っていたらしい", "かもしれない",
                     "みたいです", "そうです", "なら", "たら",
                     "から" * 200):
        assert _is_negation_trailing(accepted), accepted
    for rejected in ("からx", "みたいで", "そうで", "た",
                     "から" * 200 + "x"):
        assert not _is_negation_trailing(rejected), rejected


def test_redos_analyze_adversarial_kara_is_fast():
    import time
    start = time.perf_counter()
    result = analyze("扉は開かなかった" + "から" * 100 + "x。")
    elapsed = time.perf_counter() - start
    # Old regex needed ~1s at 20 repeats and grew ~4x per 2 more;
    # 100 repeats would not finish.  Generous bound, not a benchmark.
    assert elapsed < 5.0
    assert [c.kind for c in result.claims] == ["uncertain"]
    # Ordinary scoped negation still scopes over the clause.
    assert kinds("扉は開かなかったから、家にいた。")[0] == "negated"
