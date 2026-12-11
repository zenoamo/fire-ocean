"""Tests for durable Stage 8 learning primitives."""
from concurrent.futures import ThreadPoolExecutor

import pytest

from fire_ocean.continual import ContinualLearner
from fire_ocean.discovery import DiscoveryCandidate, DiscoveryQueue
from fire_ocean.learning_eval import compare_predictions
from fire_ocean.memory import EpisodicMemory, MemoryCorruptionError
from fire_ocean.metacognition import assess_evidence


def test_memory_round_trip_search_and_integrity(tmp_path):
    memory = EpisodicMemory(tmp_path / "memory.sqlite3")
    episode = memory.append(
        "Reservoir state can be reversed.", source="test", tags=["reservoir"]
    )
    assert memory.episodes() == [episode]
    assert memory.search("REVERSED") == [episode]
    assert memory.search("reservoir") == [episode]
    assert memory.integrity_check()


def test_memory_rejects_invalid_record_before_write(tmp_path):
    memory = EpisodicMemory(tmp_path / "memory.sqlite3")
    with pytest.raises(ValueError):
        memory.append(" ", source="test")
    with pytest.raises(ValueError):
        memory.append("valid text", source="")
    assert memory.episodes() == []


def test_memory_rejects_corrupt_database(tmp_path):
    path = tmp_path / "memory.sqlite3"
    path.write_text("not a sqlite database", encoding="utf-8")
    with pytest.raises(MemoryCorruptionError):
        EpisodicMemory(path)


def test_memory_concurrent_writes_are_not_lost(tmp_path):
    memory_path = tmp_path / "memory.sqlite3"

    def write(index):
        EpisodicMemory(memory_path).append(f"episode {index}", source="thread-test")

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(40)))

    memory = EpisodicMemory(memory_path)
    assert len(memory.episodes()) == 40
    assert memory.integrity_check()


def test_metacognition_separates_conflict_from_support():
    result = assess_evidence(
        evidence_count=3, independent_sources=2, contradiction_count=1
    )
    assert result.status == "contested"
    assert result.uncertainty > 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"evidence_count": -1, "independent_sources": 0},
        {"evidence_count": 1, "independent_sources": 2},
        {"evidence_count": 1, "independent_sources": 1, "contradiction_count": 2},
        {"evidence_count": True, "independent_sources": 1},
    ],
)
def test_metacognition_rejects_invalid_counts(kwargs):
    with pytest.raises((TypeError, ValueError)):
        assess_evidence(**kwargs)


def test_discovery_queue_persists_across_restart(tmp_path):
    path = tmp_path / "memory.sqlite3"
    first = ContinualLearner(path)
    candidate = first.ask_about(
        "reservoir", "used_for", uncertainty=0.9,
        expected_information_gain=0.8,
    )
    assert first.discovery.next_candidates() == [candidate]

    restarted = ContinualLearner(path)
    assert restarted.discovery.next_candidates() == [candidate]
    restarted.discovery.discard(candidate)
    assert len(ContinualLearner(path).discovery) == 0


def test_discovery_rejects_non_finite_scores():
    with pytest.raises(ValueError):
        DiscoveryCandidate("A", "related_to", uncertainty=float("nan"))
    with pytest.raises(ValueError):
        DiscoveryCandidate("A", "related_to", expected_information_gain=float("inf"))


def test_learning_eval_reports_paired_wins_and_rejects_regression():
    report = compare_predictions(
        ["x", "y", "z", "w"],
        ["x", "y", "wrong", "w"],
        ["x", "wrong", "z", "w"],
        minimum_samples=4,
    )
    assert report.accepted
    assert report.candidate_wins == 1
    assert report.baseline_wins == 1
    assert report.ties == 2
    assert report.delta == 0.0


def test_learning_eval_requires_minimum_sample_count():
    report = compare_predictions(["x"], ["x"], ["x"], minimum_samples=2)
    assert not report.accepted
    assert report.reason == "insufficient evaluation samples"


def test_learning_eval_rejects_non_finite_tolerance():
    with pytest.raises(ValueError):
        compare_predictions(["x"], ["x"], ["x"], allowed_regression=float("nan"))


def test_invalid_evidence_does_not_persist_observation(tmp_path):
    learner = ContinualLearner(tmp_path / "memory.sqlite3")
    with pytest.raises(ValueError):
        learner.observe(
            "This must not be stored.",
            source="test",
            evidence_count=1,
            independent_sources=2,
        )
    assert learner.memory.episodes() == []


def test_continual_learner_keeps_observation_and_evaluation_separate(tmp_path):
    learner = ContinualLearner(tmp_path / "memory.sqlite3")
    cycle = learner.observe(
        "A new observation.", source="manual-test",
        evidence_count=1, independent_sources=1,
    )
    assert cycle.episode.text == "A new observation."
    assert cycle.assessment.status == "provisional"

    report = learner.evaluate_change(
        ["a"] * 10, ["a"] * 10, ["a"] * 10, minimum_samples=10
    )
    assert report.accepted
