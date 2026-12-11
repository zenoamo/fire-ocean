"""Tests for the additive Stage 8 learning components."""
import json

import pytest

from fire_ocean.continual import ContinualLearner
from fire_ocean.discovery import DiscoveryCandidate, DiscoveryQueue
from fire_ocean.learning_eval import compare_predictions
from fire_ocean.memory import EpisodicMemory, MemoryCorruptionError
from fire_ocean.metacognition import assess_evidence


def test_memory_round_trip_and_search(tmp_path):
    memory = EpisodicMemory(tmp_path / "episodes.jsonl")
    episode = memory.append("Reservoir state can be reversed.", source="test", tags=["reservoir"])
    assert memory.episodes() == [episode]
    assert memory.search("REVERSED") == [episode]
    assert memory.search("reservoir") == [episode]


def test_memory_fails_closed_on_corrupt_record(tmp_path):
    path = tmp_path / "episodes.jsonl"
    path.write_text('{"not":"an episode"}\n', encoding="utf-8")
    with pytest.raises(MemoryCorruptionError):
        EpisodicMemory(path).episodes()


def test_memory_rejects_empty_text(tmp_path):
    with pytest.raises(ValueError):
        EpisodicMemory(tmp_path / "episodes.jsonl").append(" ", source="test")


def test_metacognition_separates_conflict_from_support():
    result = assess_evidence(evidence_count=3, independent_sources=2, contradiction_count=1)
    assert result.status == "contested"
    assert result.uncertainty > 0.0


def test_metacognition_rejects_impossible_source_count():
    with pytest.raises(ValueError):
        assess_evidence(evidence_count=1, independent_sources=2)


def test_discovery_queue_deduplicates_and_ranks():
    queue = DiscoveryQueue()
    low = DiscoveryCandidate("A", "related_to", uncertainty=0.5, expected_information_gain=0.2)
    high = DiscoveryCandidate("B", "is_a", uncertainty=1.0, expected_information_gain=0.9)
    queue.add(low)
    queue.add(high)
    queue.add(DiscoveryCandidate("A", "related_to", uncertainty=1.0, expected_information_gain=0.8))
    assert len(queue) == 2
    assert queue.next_candidates()[0] == high
    assert queue.next_candidates()[1].priority == 0.8


def test_learning_eval_rejects_regression():
    report = compare_predictions(
        ["x", "y", "z", "w"],
        ["x", "y", "z", "w"],
        ["x", "wrong", "z", "wrong"],
        minimum_samples=4,
    )
    assert not report.accepted
    assert report.delta < 0


def test_learning_eval_requires_minimum_sample_count():
    report = compare_predictions(["x"], ["x"], ["x"], minimum_samples=2)
    assert not report.accepted
    assert report.reason == "insufficient evaluation samples"


def test_continual_learner_keeps_observation_and_evaluation_separate(tmp_path):
    learner = ContinualLearner(tmp_path / "episodes.jsonl")
    cycle = learner.observe(
        "A new observation.",
        source="manual-test",
        evidence_count=1,
        independent_sources=1,
    )
    assert cycle.episode.text == "A new observation."
    assert cycle.assessment.status == "provisional"

    candidate = learner.ask_about("reservoir", "used_for")
    assert candidate in learner.discovery.next_candidates()

    report = learner.evaluate_change(
        ["a"] * 10, ["a"] * 10, ["a"] * 10, minimum_samples=10
    )
    assert report.accepted
