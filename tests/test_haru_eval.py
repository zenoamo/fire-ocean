"""Tests for HARU evaluation schema/scorer (same-author dev set).

These are contract tests for the measurement plumbing.  The dev
set is SAME-AUTHOR DEV -- NOT independent evaluation; no accuracy
claim is made or asserted here beyond metrics staying in [0, 1]
and the scorer arithmetic being exact on synthetic runners.
"""

import json
from collections import Counter

import pytest

from fire_ocean.haru_eval import (
    CATEGORIES,
    DEV_LABEL,
    ClaimPattern,
    ClaimView,
    EvalCase,
    EvalSchemaError,
    core_normalize,
    default_dev_set_path,
    format_report,
    load_dataset,
    parse_dataset,
    pattern_matches,
    score_cases,
    score_dataset,
)

DEV_CATEGORIES = [c for c in CATEGORIES if c != "causal"]


def _case(**overrides):
    base = {"id": "x-01", "text": "猫は魚を食べた。",
            "expected_asserted": [
                {"subject": "猫", "predicate": "食べた",
                 "object": "魚"}],
            "forbidden_asserted": [],
            "category": "paraphrase", "notes": ""}
    base.update(overrides)
    return base


# --- schema validation -----------------------------------------------------

@pytest.mark.parametrize("data,match", [
    (42, "top level"),
    ({"cases": "nope"}, "cases must be a list"),
    ({"cases": []}, "must not be empty"),
    ({"label": "", "cases": [_case()]}, "label"),
    ([_case(id="")], "id must be"),
    ([_case(text="  ")], "text must be"),
    ([_case(category="Not Snake")], "snake_case"),
    ([_case(notes=3)], "notes must be a string"),
    ([_case(bogus=1)], "unknown case keys"),
    ([_case(expected_asserted={})], "must be a list"),
    ([_case(expected_asserted=[{"subject": "猫"}])],
     "requires a predicate"),
    ([_case(expected_asserted=[
        {"predicate": "食べた", "extra": 1}])], "unknown claim keys"),
    ([_case(expected_asserted=[{"predicate": 3}])],
     "string or null"),
    ([_case(expected_asserted=[{"predicate": " "}])],
     "must not be empty"),
    ([_case(forbidden_asserted=[{"object": "魚"}])],
     "at least one of subject/predicate"),
    ([_case(), _case()], "duplicate case id"),
    (["not-a-case"], "case must be an object"),
])
def test_schema_errors_are_clear(data, match):
    with pytest.raises(EvalSchemaError, match=match):
        parse_dataset(data)


def test_load_dataset_missing_and_invalid_json(tmp_path):
    with pytest.raises(EvalSchemaError, match="cannot read"):
        load_dataset(tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(EvalSchemaError, match="not valid JSON"):
        load_dataset(bad)


def test_bare_list_dataset_defaults_label():
    dataset = parse_dataset([_case()])
    assert dataset.label == "unlabelled dataset"
    assert dataset.cases[0].expected_asserted[0].subject == "猫"


# --- matching ---------------------------------------------------------------

def test_core_normalize():
    assert core_normalize(" 猫 。") == "猫"
    assert core_normalize("学生だ", predicate=True) == "学生"
    assert core_normalize(None) == ""


def test_pattern_matches_only_asserted():
    pattern = ClaimPattern(subject="猫", predicate="食べた",
                           object="魚")
    assert pattern_matches(
        pattern, ClaimView("asserted", "猫", "食べた", "魚"))
    assert not pattern_matches(
        pattern, ClaimView("reported", "猫", "食べた", "魚"))
    assert not pattern_matches(
        pattern, ClaimView("negated", "猫", "食べなかった", "魚"))


def test_pattern_matches_nominalized_content_and_wildcards():
    # HARU puts nominalized content in object with predicate だ.
    assert pattern_matches(
        ClaimPattern(subject="扉", predicate="開いた"),
        ClaimView("asserted", "扉", "だ", "開いたという話"))
    # "*" requires a present subject; null is don't-care.
    invented = ClaimPattern(subject="*", predicate="読んだ")
    assert pattern_matches(
        invented, ClaimView("asserted", "彼", "読んだ", "本"))
    assert not pattern_matches(
        invented, ClaimView("asserted", None, "読んだ", "本"))
    assert pattern_matches(
        ClaimPattern(predicate="読んだ"),
        ClaimView("asserted", None, "読んだ", "本"))


# --- scorer math on synthetic runners ----------------------------------------

def _synthetic_cases():
    return [
        EvalCase(id="a", text="a", category="paraphrase",
                 expected_asserted=(
                     ClaimPattern("猫", "食べた", "魚"),
                     ClaimPattern("犬", "走った")),
                 forbidden_asserted=(
                     ClaimPattern("猫", "寝た"),)),
        EvalCase(id="b", text="b", category="negation",
                 expected_asserted=(),
                 forbidden_asserted=(
                     ClaimPattern("扉", "開いた"),
                     ClaimPattern("扉", "開いた", None))),
        EvalCase(id="c", text="c", category="negation",
                 expected_asserted=(
                     ClaimPattern("鳥", "鳴いた"),)),
        EvalCase(id="d", text="d", category="tense",
                 expected_asserted=()),
    ]


def _synthetic_runner(text):
    return {
        # 1/2 expected recovered, no forbidden, PASS, covered.
        "a": ([ClaimView("asserted", "猫", "食べた", "魚")], "PASS"),
        # Two forbidden patterns hit in one case, HOLD, covered.
        "b": ([ClaimView("asserted", "扉", "開いた")], "HOLD"),
        # Expected missed (held instead), FAIL, not covered.
        "c": ([ClaimView("uncertain", "鳥", "鳴いた")], "FAIL"),
        # Nothing at all, UNVERIFIED, not covered.
        "d": ([], "UNVERIFIED"),
    }[text]


def test_scorer_math_exact():
    report = score_cases(_synthetic_cases(), _synthetic_runner,
                         label=DEV_LABEL)
    m = report.overall
    assert m.cases == 4
    assert (m.expected_recovered, m.expected_total) == (1, 3)
    assert m.recovery == pytest.approx(1 / 3)
    assert m.forbidden_hits == 2          # raw pattern hits
    assert m.forbidden_cases == 1         # rate numerator is cases
    assert m.false_acceptance_rate == pytest.approx(0.25)
    assert m.hold_rate == pytest.approx(0.25)
    assert m.rejection_rate == pytest.approx(0.25)
    assert m.coverage == pytest.approx(0.5)
    assert (m.pass_cases, m.hold_cases, m.fail_cases,
            m.unverified_cases) == (1, 1, 1, 1)

    negation = report.per_category["negation"]
    assert negation.cases == 2
    assert negation.recovery == 0.0       # 0/1, denominator shown
    assert negation.false_acceptance_rate == pytest.approx(0.5)
    assert negation.coverage == pytest.approx(0.5)

    for metrics in [m, *report.per_category.values()]:
        for rate in (metrics.recovery,
                     metrics.false_acceptance_rate,
                     metrics.hold_rate, metrics.rejection_rate,
                     metrics.coverage):
            assert 0.0 <= rate <= 1.0


def test_duplicate_expected_needs_distinct_claims():
    case = EvalCase(
        id="dup", text="x", category="paraphrase",
        expected_asserted=(ClaimPattern("猫", "食べた"),
                           ClaimPattern("猫", "食べた")))
    runner = lambda text: (  # noqa: E731
        [ClaimView("asserted", "猫", "食べた")], "PASS")
    result = score_cases([case], runner).case_results[0]
    assert result.expected_recovered == 1


def test_zero_denominator_recovery_is_zero_with_counts():
    case = EvalCase(id="z", text="x", category="negation")
    report = score_cases([case], lambda text: ([], "HOLD"))
    assert report.overall.recovery == 0.0
    assert report.overall.expected_total == 0


# --- dev set ------------------------------------------------------------------

def test_dev_set_loads_covers_categories_and_runs():
    dataset = load_dataset(default_dev_set_path())
    assert dataset.label == DEV_LABEL
    counts = Counter(c.category for c in dataset.cases)
    for category in DEV_CATEGORIES:
        assert counts[category] >= 3, category
    assert set(counts) <= set(CATEGORIES)

    report = score_dataset(dataset)
    assert report.label == DEV_LABEL
    assert report.overall.cases == len(dataset.cases)
    assert set(report.per_category) == set(counts)
    for metrics in [report.overall,
                    *report.per_category.values()]:
        for rate in (metrics.recovery,
                     metrics.false_acceptance_rate,
                     metrics.hold_rate, metrics.rejection_rate,
                     metrics.coverage):
            assert 0.0 <= rate <= 1.0
    # Gate distribution accounts for every case.
    m = report.overall
    assert m.pass_cases + m.hold_cases + m.fail_cases \
        + m.unverified_cases == m.cases
    text = format_report(report)
    assert DEV_LABEL in text
    assert "OVERALL" in text
    # Report is JSON-serializable for external tooling.
    json.dumps(report.to_dict(), ensure_ascii=False)
