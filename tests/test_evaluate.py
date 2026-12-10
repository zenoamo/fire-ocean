"""Stage 7 evaluation harness: Koi's five criteria on the fixture."""

import os
import subprocess
import sys
from pathlib import Path

from fire_ocean.evaluate import evaluate_stage7, format_scorecard

REPO = Path(__file__).resolve().parents[1]


def _by_name():
    return {c.name: c for c in evaluate_stage7().criteria}


def test_scorecard_covers_exactly_the_five_criteria():
    scorecard = evaluate_stage7()
    assert [c.name for c in scorecard.criteria] == [
        "Knowledge Acquisition", "Source Attribution",
        "Contradiction Detection", "Knowledge Revision",
        "Reproducibility"]
    assert scorecard.all_passed


def test_knowledge_acquisition_metrics():
    m = _by_name()["Knowledge Acquisition"].metrics
    assert m["unknown_terms"] == 4 and m["terms_learned"] == 4
    assert m["learned_fraction"] == 1.0
    assert m["triples_added"] == 14
    assert m["correct_triple_recall"] == 1.0
    assert m["verification_before"] == 0.75
    assert m["verification_after"] == 1.0


def test_source_attribution_metrics():
    m = _by_name()["Source Attribution"].metrics
    # 14 web-learned triples (human- and agent-found) + 1 human-taught.
    assert m["attribution_triples"] == 15
    assert m["attribution_exact"] == 1.0
    assert m["attribution_sources"] == 1.0
    assert m["attribution_who"] == 1.0


def test_contradiction_detection_and_revision_metrics():
    criteria = _by_name()
    d = criteria["Contradiction Detection"].metrics
    assert d["contradictions_flagged"] == 2
    assert d["contradiction_precision"] == 1.0
    assert d["contradiction_recall"] == 1.0
    r = criteria["Knowledge Revision"].metrics
    assert r["wrong_removed_fraction"] == 1.0
    assert r["correct_retained_fraction"] == 1.0
    assert r["verification_after"] > r["verification_before"]


def test_reproducibility_exact_equality():
    c = _by_name()["Reproducibility"]
    assert c.passed
    assert c.metrics["hash_equal"] == 1.0
    assert c.metrics["components_equal"] == c.metrics["components_total"]


def test_reproducibility_across_processes_and_hash_seeds():
    # Set iteration order varies with PYTHONHASHSEED; the scorecard
    # (including audit-log-dependent hashes) must not.
    outputs = []
    for seed in ("0", "2"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        result = subprocess.run(
            [sys.executable, str(REPO / "examples" / "evaluate_stage7.py")],
            capture_output=True, text=True, env=env, timeout=60)
        assert result.returncode == 0, result.stderr
        outputs.append(result.stdout)
    assert outputs[0] == outputs[1]
    assert "Overall: PASS (5/5 criteria)" in outputs[0]


def test_format_scorecard_lists_criteria_and_thresholds():
    text = format_scorecard(evaluate_stage7())
    for name in ("Knowledge Acquisition", "Source Attribution",
                 "Contradiction Detection", "Knowledge Revision",
                 "Reproducibility"):
        assert name in text
    assert text.count("threshold:") == 5
    assert "FAIL" not in text
