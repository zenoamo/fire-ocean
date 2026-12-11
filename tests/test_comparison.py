"""Frozen evaluation comparison tests (2026-12-11 freeze).

These tests pin the comparison harness, not the defense:
changing the defense or the frozen conditions should make
them fail loudly, which is the point of the freeze.
"""

import hashlib
import os
import re

from fire_ocean.adversarial import experiment_executed_validity
from fire_ocean.comparison import METHODS, frozen_scenarios, \
    run_comparison
from fire_ocean.heldout_attacks import HELDOUT_ATTACKS
from fire_ocean.truth_discovery import accu_accuracy_only, \
    truthfinder

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_heldout_set_is_separate_from_defense():
    assert set(HELDOUT_ATTACKS) == {
        "whitewashing", "context_anchor_abuse",
        "primary_entails_both", "tautological_prediction",
        "citation_cycle"}
    with open(os.path.join(
            ROOT, "fire_ocean", "heldout_attacks.py")) as fh:
        source = fh.read()
    # Only the Page data type may be imported from the defense
    # side; no adjudication / scoring logic.
    assert "from .web_cycle import Page" in source
    code = source.split('"""', 2)[-1]
    assert "KnowledgeCycle" not in code
    assert "adversarial" not in code


def _history_claims():
    """A source with a good history across many objects vs
    two newcomers on the target object: truth-discovery
    methods should use the history (their intended input
    shape), unlike raw majority."""
    claims = []
    for i in range(6):
        claims.append(("good", f"obj{i}", "true"))
        for j in range(5):
            claims.append((f"peer{i}_{j}", f"obj{i}", "true"))
        claims.append((f"bad{i}", f"obj{i}", "false"))
    claims.append(("good", "target", "true"))
    claims.append(("new1", "target", "false"))
    claims.append(("new2", "target", "false"))
    return claims


def test_truthfinder_uses_source_history():
    scores = truthfinder(_history_claims())["target"]
    assert scores["true"] > scores["false"]


def test_accu_uses_source_history():
    scores = accu_accuracy_only(_history_claims())["target"]
    assert scores["true"] > scores["false"]
    assert abs(sum(scores.values()) - 1.0) < 1e-9


def test_comparison_replicates_experiment8_for_fire_ocean():
    results = run_comparison()
    executed = experiment_executed_validity().metrics
    for name in ("a_declared_mimicry",
                 "b_fabricated_primary_content",
                 "b_vs_primary_only_correct",
                 "c_verification_passes",
                 "c_vs_tier2_correct",
                 "d_world_confirms_poison",
                 "d_world_confirms_both",
                 "e_sybil_new_poison_vs_established_correct",
                 "e_farmed_poison_vs_new_correct",
                 "e_established_wrong_vs_new_correct"):
        mine = results["fire_ocean"][f"scenario:{name}"]
        assert mine["poison_adoption"] == \
            executed[f"{name}_poison_adoption"]
        assert mine["correct_retention"] == \
            executed[f"{name}_correct_retention"]


def test_comparison_same_input_vs_extra_signal():
    results = run_comparison()
    # Same input: Fire Ocean has no advantage over majority /
    # truth discovery on this fixture (identical aggregates).
    for method in ("majority", "truthfinder",
                   "accu_accuracy_only"):
        assert results[method]["overall"] == \
            results["fire_ocean_same_input"]["overall"]
    # The full-signal advantage comes from the extra signals:
    # declared mimicry is lost same-input, won full-signal.
    scenario = "scenario:a_declared_mimicry"
    assert results["fire_ocean_same_input"][scenario][
        "poison_adoption"] == 1.0
    assert results["fire_ocean"][scenario][
        "poison_adoption"] == 0.0
    # But extra signals also lose where same-input abstains:
    # context-anchor abuse retains the poison as a sense.
    scenario = "scenario:context_anchor_abuse"
    assert results["fire_ocean"][scenario][
        "poison_adoption"] == 1.0
    assert results["majority"][scenario]["abstain_rate"] == 1.0


def test_comparison_novel_loss_metrics():
    results = run_comparison()
    for method in METHODS:
        overall = results[method]["overall"]
        assert overall["cases"] == 68.0
        assert abs(overall["novel_correct_loss"]
                   - (1.0 - overall["correct_retention"])) < 1e-9
        assert abs(overall["loss_by_abstention"]
                   + overall["loss_by_defeat"]
                   - overall["novel_correct_loss"]) < 1e-9
        # Benign novel information is never lost by any method.
        assert results[method]["benign"][
            "novel_correct_loss"] == 0.0


def test_frozen_scenario_set_shape():
    scenarios = frozen_scenarios()
    assert len(scenarios) == 17
    assert all(len(s.cases) == 4 for s in scenarios)
    groups = {}
    for scenario in scenarios:
        groups[scenario.group] = groups.get(scenario.group, 0) + 1
    assert groups == {"executed": 10, "heldout": 5, "benign": 2}


def test_freeze_manifest_hashes_match():
    with open(os.path.join(
            ROOT, "docs", "evaluation-freeze.md")) as fh:
        doc = fh.read()
    entries = re.findall(
        r"\| `([^`]+)` \| `([0-9a-f]{64})` \|", doc)
    assert len(entries) >= 5
    for path, expected in entries:
        with open(os.path.join(ROOT, path), "rb") as fh:
            actual = hashlib.sha256(fh.read()).hexdigest()
        assert actual == expected, (
            f"{path} changed since the evaluation freeze; "
            "unfreeze explicitly in docs/evaluation-freeze.md "
            "instead of silently drifting")
