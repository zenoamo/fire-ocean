"""Real-prose opinion holding + livedoor prose eval invariants.

Opinion/evaluative predicates (彼は幸運だった) have the
surface shape of facts; they are held uncertain with reason
"opinion", never asserted.  Position matters: an evaluative
word inside the subject phrase with a factual main predicate
stays asserted, and basic descriptive adjectives are not
opinion cues.  Example sentences here are invented; the
livedoor sample lives in examples/haru_prose_eval.py.
"""

import importlib.util
from pathlib import Path

from fire_ocean.haru_language import analyze, opinion_cues_in


def kinds(text):
    return [c.kind for c in analyze(text).claims]


def test_evaluative_predicate_is_held_opinion():
    claim = analyze("彼は幸運だった。").claims[0]
    assert claim.kind == "uncertain"
    assert claim.reason == "opinion"
    assert "幸運" in claim.cues


def test_evaluative_modifier_of_predicate_noun_is_held():
    # Topic carried over / no topic: copula-final clause is
    # all predicate, relative modifiers included.
    assert kinds("機能的な面で優れた端末だ。") == ["uncertain"]
    assert kinds("相性も抜群。") == ["uncertain"]


def test_stance_noun_predicate_is_held():
    claim = analyze("それは主観的な意見です。").claims[0]
    assert claim.kind == "uncertain"
    assert claim.reason == "opinion"


def test_stance_verb_is_held():
    assert kinds("私はそう感じます。") == ["uncertain"]


def test_inflected_evaluative_adjective_is_held():
    claim = analyze("生徒が書いた作文は面白かった。").claims[0]
    assert claim.kind == "uncertain"
    assert claim.reason == "opinion"
    # Structural extraction is unchanged by the holding.
    assert claim.subject == "作文"
    assert claim.predicate == "面白かった"


def test_evaluative_word_in_subject_phrase_stays_asserted():
    assert kinds("最高気温は35度だった。") == ["asserted"]
    assert kinds("優れた選手が優勝した。") == ["asserted"]


def test_descriptive_adjectives_stay_asserted():
    assert kinds("この部屋は広い。") == ["asserted"]
    assert kinds("空は青く、海は広い。") == ["asserted", "asserted"]


def test_opinion_noun_in_object_position_stays_asserted():
    assert kinds("彼は意見を聞いた。") == ["asserted"]
    assert opinion_cues_in("彼は意見を聞いた") == []


def test_negated_opinion_stays_negated():
    assert kinds("彼は幸運ではない。") == ["negated"]


def test_plain_facts_unchanged():
    assert kinds("猫は動物だ。") == ["asserted"]
    assert kinds("東京は日本の首都だ。") == ["asserted"]
    assert kinds("彼は本を読んだ。") == ["asserted"]


def _load_prose_eval():
    path = (Path(__file__).resolve().parents[1]
            / "examples" / "haru_prose_eval.py")
    spec = importlib.util.spec_from_file_location(
        "haru_prose_eval", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prose_eval_sample_shape_and_no_opinion_false_pass():
    module = _load_prose_eval()
    assert len(module.CASES) == 50
    assert len({case[0] for case in module.CASES}) == 50
    result = module.evaluate()
    # Baseline before opinion holding: fp=14, precision=0.222,
    # recovery=4/9.  Opinion holding must cut false passes
    # without losing any recovered fact.
    assert result["fp"] <= 7
    assert result["asserted_precision"] > 0.30
    assert result["tp"] == 4
    assert result["false_pass_categories"].get("opinion", 0) == 0
