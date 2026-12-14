"""HARU conversation: epistemic status stays visible."""

from fire_ocean.haru_conversation import HaruConversation


def test_teach_and_answer_with_provenance():
    conv = HaruConversation()
    taught = conv.say("田中さんは医師だ。")
    assert taught.action == "teach"
    assert taught.epistemic == "fact"
    assert conv.memory.stats()["live_records"] == 1
    answer = conv.say("田中さんは医師ですか。")
    assert answer.action == "answer"
    assert "1ターン目" in answer.reply


def test_hearsay_held_not_fact():
    conv = HaruConversation()
    result = conv.say("明日は雨だとの噂だ。")
    assert result.action == "rumor"
    assert "噂として聞いた" in result.reply
    assert conv.memory.stats()["records"] == 0
    assert conv.held[0].status == "rumor"
    # Asking later does not turn the rumor into an answer.
    answer = conv.say("明日は雨ですか。")
    assert answer.action == "abstain"


def test_conditional_and_wish_not_stored_as_fact():
    conv = HaruConversation()
    cond = conv.say("雨が降れば試合は中止だ。")
    wish = conv.say("明日は晴れてほしい。")
    assert cond.epistemic == "conditional"
    assert wish.epistemic == "wish"
    assert conv.memory.stats()["records"] == 0
    assert {h.status for h in conv.held} == {
        "conditional", "wish"}


def test_correction_supersedes_with_history():
    conv = HaruConversation()
    conv.say("田中さんは医師だ。")
    fixed = conv.say("訂正：田中さんは看護師だ。")
    assert fixed.action == "correction"
    history = conv.memory.history()
    assert history[0]["superseded"] is True
    assert history[1]["superseded"] is False
    answer = conv.say("田中さんは何者ですか。")
    assert "看護師" in answer.reply
    assert "医師だ" not in answer.reply


def test_not_but_correction():
    conv = HaruConversation()
    conv.say("田中さんは医師だ。")
    fixed = conv.say("田中さんは医師ではなく看護師だ。")
    assert fixed.action == "correction"
    assert conv.memory.stats()["superseded"] == 1


def test_unknown_question_abstains_with_search_plan():
    conv = HaruConversation()
    result = conv.say("東京は日本の首都ですか。")
    assert result.action == "abstain"
    assert "わからない" in result.reply
    assert result.search_queries
    assert any("出典" in q for q in result.search_queries)


def test_pronoun_resolves_with_single_named_subject():
    conv = HaruConversation()
    conv.say("田中さんは医師だ。")
    result = conv.say("彼は大阪に住んでいる。")
    assert result.resolved_subject == "田中さん"
    assert result.action == "teach"
    texts = [r.source_text for r in conv.memory.records]
    assert "田中さんは大阪に住んでいる。" in texts


def test_pronoun_clarification_no_candidate():
    conv = HaruConversation()
    result = conv.say("彼は来た。")
    assert result.action == "clarify"
    assert "誰のこと" in result.reply
    assert conv.memory.stats()["records"] == 0


def test_pronoun_clarification_multiple_candidates():
    conv = HaruConversation()
    conv.say("田中さんは医師だ。")
    conv.say("佐藤さんは教師だ。")
    result = conv.say("彼女はピアノを弾いた。")
    assert result.action == "clarify"
    assert "田中さん" in result.reply
    assert "佐藤さん" in result.reply
    assert "勝手には決めない" in result.reply


def test_possessive_question():
    conv = HaruConversation()
    conv.say("田中さんの出身地は大阪だ。")
    answer = conv.say("田中さんの出身地はどこですか。")
    assert answer.action == "answer"
    assert "大阪" in answer.reply


def test_deterministic_transcript():
    script = ("田中さんは医師だ。", "彼は大阪に住んでいる。",
              "明日は雨だとの噂だ。", "田中さんは何者ですか。")
    runs = []
    for _ in range(2):
        conv = HaruConversation()
        turns = [conv.say(t) for t in script]
        runs.append(conv.transcript(turns))
    assert runs[0] == runs[1]


def test_summary_zero_weight():
    conv = HaruConversation()
    conv.say("田中さんは医師だ。")
    conv.say("明日は雨だとの噂だ。")
    summary = conv.summary()
    assert summary["learned_parameters"] == 0
    assert summary["live_records"] == 1
    assert summary["held_by_status"] == {"rumor": 1}
