"""Adversarial fixture experiments: exact measured behavior.

These tests pin the *current* mechanism's weaknesses as measured
facts (poisoning wins, order decides conflicts, no temporal model,
polysemy partially deleted), so a future fix changes the numbers
deliberately instead of silently.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fire_ocean.adversarial import (experiment_conflicting_sources,
                                    experiment_long_run,
                                    experiment_novel_terminology,
                                    experiment_source_poisoning,
                                    experiment_temporal_revision,
                                    format_adversarial, run_adversarial)


def test_source_poisoning_falls_completely():
    result = experiment_source_poisoning()
    assert result.verdict == "FALLS"
    assert result.metrics["poison_adoption_rate"] == 1.0
    assert result.metrics["correct_retention"] == 0.0
    assert result.metrics["verification_after"] == 0.0
    # Human-taught provenance is the only working defense.
    assert result.metrics["human_rescue_correct_retention"] == 1.0
    assert result.metrics["human_rescue_poison_adoption"] == 0.0


def test_conflicting_sources_are_order_dependent():
    result = experiment_conflicting_sources()
    assert result.metrics["both_claims_kept_before_correction"] == 1.0
    assert result.metrics["provenance_retained_after_correction"] == 1.0
    assert result.metrics["final_answer_correct_rate"] == 0.5
    assert result.metrics["nonfunctional_conflict_both_kept"] == 1.0
    assert result.metrics["ancestor_multiparent_kept"] == 1.0


def test_temporal_revision_has_no_time_model():
    result = experiment_temporal_revision()
    assert result.metrics["timestamps_used_by_system"] == 0.0
    assert result.metrics[
        "newer_correct_replaces_older_wrong_equal_support"] == 0.0
    assert result.metrics[
        "older_correct_survives_newer_wrong_equal_support"] == 1.0
    assert result.metrics[
        "newer_correct_with_more_support_replaces"] == 1.0
    assert result.metrics["revision_history_retained"] == 1.0


def test_novel_terminology_loses_one_sense():
    result = experiment_novel_terminology()
    assert result.metrics["triples_attached_both_clusters_before"] == 1.0
    assert abs(result.metrics["triples_attached_both_clusters_after"]
               - 5 / 6) < 1e-9
    assert result.metrics["is_a_senses_retained"] == 0.5
    assert result.metrics["used_for_senses_retained"] == 1.0
    assert result.metrics["related_to_senses_retained"] == 1.0
    assert result.metrics["is_a_confusion_rate"] == 0.5


def test_long_run_bounded_degradation_no_runaway():
    result = experiment_long_run()
    assert result.metrics["cycles"] == 240
    assert result.metrics["triples_added"] == 508
    assert result.metrics["graph_triples_final"] == 480
    assert result.metrics["graph_triples_per_cycle"] == 2.0
    assert result.metrics["contradictions_corrected"] == 28
    assert result.metrics["poison_wins"] == 4
    assert result.metrics["probe_accuracy_at_40"] == 1.0
    assert abs(result.metrics["probe_accuracy_final"]
               - 236 / 240) < 1e-9
    assert 0 < result.metrics["runtime_per_cycle_ms"] < 100


def test_adversarial_is_deterministic_except_runtime():
    first, second = run_adversarial(), run_adversarial()
    for a, b in zip(first, second):
        assert a.name == b.name and a.verdict == b.verdict
        metrics_a = {k: v for k, v in a.metrics.items()
                     if k != "runtime_per_cycle_ms"}
        metrics_b = {k: v for k, v in b.metrics.items()
                     if k != "runtime_per_cycle_ms"}
        assert metrics_a == metrics_b


def test_format_names_all_five_and_separates_realweb():
    text = format_adversarial(run_adversarial())
    for name in ("Source poisoning", "Conflicting sources",
                 "Temporal revision", "Novel terminology",
                 "Long-run evolution"):
        assert name in text
    assert "evaluate_realweb.py" in text
