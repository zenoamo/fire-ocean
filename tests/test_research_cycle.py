"""The v0.1 research cycle, from observation through a stored journal."""

from __future__ import annotations

import json

from fire_ocean.graph import Triple
from fire_ocean.heldout_families import make_bitflip_world, make_cycle_world
from fire_ocean.limit_diagnosis import TRAIN_CONSISTENCY, WORD_LENGTH
from fire_ocean.representation_holdout import random_split
from fire_ocean.research_cycle import comparable, load_experiment, run_research_cycle
from fire_ocean.structure_search import SearchConfig
from fire_ocean.version import __version__


def _cycle(tmp_path, experiment_id, *, seed=1, n=4, memory=True, **kwargs):
    world = make_cycle_world(seed, n=n)
    train, held = random_split(world.task, seed, 0.5)
    return run_research_cycle(
        train, held, world.entities, seed=seed, experiment_id=experiment_id,
        dataset_id="synthetic-cycle", journal_dir=tmp_path,
        oracle_triples=world.task, source="synthetic",
        memory_path=tmp_path / "memory.sqlite3" if memory else None,
        execute_limit=4, **kwargs)


def test_research_cycle_runs_through_memory(tmp_path):
    report = _cycle(tmp_path, "cycle-basic")
    assert report["pipeline_status"] == "completed"
    assert report["hypothesis_accepted"] is False
    assert report["persisted"] is True
    names = [item["name"] for item in report["layers"]]
    assert names == [
        "observation", "knowledge", "reasoning", "hypothesis",
        "evaluation", "active_identification", "memory", "orchestration",
    ]
    assert all(item["status"] == "completed" for item in report["layers"])
    assert report["system_version"] == __version__ == "0.1.0"
    stored = load_experiment(report["journal_path"])
    assert stored["experiment_id"] == "cycle-basic"
    kinds = {item["record_type"] for item in stored["records"]}
    assert "Prediction" in kinds
    assert "ObservationCandidate" in kinds
    assert "EvaluationResult" in kinds
    assert "MemoryRecord" in kinds


def test_competing_hypotheses_are_not_accepted(tmp_path):
    report = _cycle(tmp_path, "cycle-withhold", seed=2)
    hypothesis = next(item for item in report["layers"] if item["name"] == "hypothesis")
    assert hypothesis["detail"]["commitment"] == "withheld"
    assert hypothesis["detail"]["audit_status"] != "SUPPORTED"
    assert report["discovered_rules"] == []
    assert report["supported_emitted"] is False
    assert report["hypothesis_accepted"] is False


def test_mismatch_is_stored_as_evidence(tmp_path):
    world = make_bitflip_world(400, dim=2)
    train, held = random_split(world.task, 400, 0.5)
    report = run_research_cycle(
        train, held, world.entities, seed=400, experiment_id="bitflip-400",
        dataset_id="synthetic-bitflip", journal_dir=tmp_path,
        oracle_triples=world.task, source="synthetic", execute_limit=4)
    active = next(
        item for item in report["layers"] if item["name"] == "active_identification")
    mismatches = [
        item for item in active["detail"]["comparisons"] if item["verdict"] == "MISMATCH"]
    assert mismatches
    history = active["detail"]["state_history"][0]
    assert history["after_state"] != "SUPPORTED"
    assert any(item["record_type"] == "Evidence" and item["state"] == "acquired"
               for item in report["records"])


def test_frozen_prediction_survives_the_journal(tmp_path):
    report = _cycle(tmp_path, "cycle-freeze", seed=3)
    prediction = next(item for item in report["records"] if item["record_type"] == "Prediction")
    original = prediction["payload"]["predicted_outcome"]
    prediction["payload"]["predicted_outcome"] = "rewritten"
    stored = load_experiment(report["journal_path"])
    reloaded = next(item for item in stored["records"] if item["record_id"] == prediction["record_id"])
    assert reloaded["payload"]["predicted_outcome"] == original
    assert reloaded["payload"]["prediction_status"] == "frozen"


def test_journal_reloads_the_same_cycle(tmp_path):
    report = _cycle(tmp_path, "cycle-reload", seed=4)
    stored = load_experiment(report["journal_path"])
    assert comparable(stored) == comparable(report)
    assert stored["seed"] == 4
    assert stored["gate"]["train_consistency"] == 0.999


def test_reservoir_roundtrip_stays_exact_and_separate(tmp_path):
    report = _cycle(tmp_path, "cycle-rcrc", seed=5)
    memory = next(item for item in report["layers"] if item["name"] == "memory")
    reservoir = memory["detail"]["reservoir"]
    assert reservoir["verdict"] == "EXACT_MATCH"
    assert reservoir["float_tolerance_used"] is False
    assert reservoir["features_used"] is False
    assert reservoir["hypothesis_score_used"] is False
    assert TRAIN_CONSISTENCY == 0.999
    assert WORD_LENGTH == 3
    assert SearchConfig().min_conditional == 1.0


def test_held_relation_does_not_enter_candidates(tmp_path):
    train = [Triple("a", "seen", "b"), Triple("b", "seen", "a"), Triple("c", "seen", "a")]
    held = [Triple("a", "secret", "held-object")]
    report = run_research_cycle(
        train, held, ["a", "b", "c"], seed=0, experiment_id="leak-check",
        dataset_id="synthetic-leak", journal_dir=tmp_path,
        oracle_triples=train + held, source="synthetic", execute_limit=4)
    candidates = [
        item for item in report["records"] if item["record_type"] == "ObservationCandidate"]
    assert all(item["payload"]["conditions"]["relation"] != "secret" for item in candidates)
    assert report["layers"][0]["detail"]["held_stored_as_facts"] == 0


def test_injected_fault_stops_later_layers(tmp_path):
    report = _cycle(tmp_path, "cycle-fault", seed=6, fault_at="reasoning")
    assert report["pipeline_status"] == "failed"
    assert report["hypothesis_accepted"] is False
    by_name = {item["name"]: item["status"] for item in report["layers"]}
    assert by_name["observation"] == "completed"
    assert by_name["knowledge"] == "completed"
    assert by_name["reasoning"] == "failed"
    assert by_name["hypothesis"] == "not_run"
    assert by_name["active_identification"] == "not_run"
    assert report["failure"]["layer"] == "reasoning"
    stored = load_experiment(report["journal_path"])
    assert stored["pipeline_status"] == "failed"


def test_same_seed_matches_except_the_clock(tmp_path):
    first = _cycle(tmp_path, "cycle-rep-a", seed=7, memory=False)
    second = _cycle(tmp_path, "cycle-rep-b", seed=7, memory=False)
    assert first["pipeline_status"] == "completed"
    assert comparable(first) == comparable(second)


def test_duplicate_experiment_does_not_replace_the_journal(tmp_path):
    first = _cycle(tmp_path, "cycle-once", seed=8)
    raw = (tmp_path / "cycle-once.json").read_text(encoding="utf-8")
    second = _cycle(tmp_path, "cycle-once", seed=9)
    assert second["pipeline_status"] == "duplicate"
    assert second["hypothesis_accepted"] is False
    assert (tmp_path / "cycle-once.json").read_text(encoding="utf-8") == raw
    assert json.loads(raw)["seed"] == first["seed"] == 8


def test_invalid_observation_fails_before_hypotheses(tmp_path):
    report = run_research_cycle(
        ["not-a-triple"], [], ["a"], seed=0, experiment_id="bad-input",
        dataset_id="synthetic-bad", journal_dir=tmp_path, source="synthetic")
    assert report["pipeline_status"] == "failed"
    assert report["failure"]["layer"] == "observation"
    assert report["hypothesis_accepted"] is False
    by_name = {item["name"]: item["status"] for item in report["layers"]}
    assert by_name["knowledge"] == "not_run"
    assert by_name["hypothesis"] == "not_run"


def test_comparable_handles_duplicate_report(tmp_path):
    _cycle(tmp_path, "cycle-dup-cmp", seed=8)
    duplicate = _cycle(tmp_path, "cycle-dup-cmp", seed=9)
    assert duplicate["pipeline_status"] == "duplicate"
    assert comparable(duplicate)["records"] == []


def test_negative_execute_limit_is_rejected(tmp_path):
    try:
        run_research_cycle(
            [], [], [], seed=0, experiment_id="bad-limit",
            dataset_id="synthetic-bad", journal_dir=tmp_path,
            execute_limit=-1)
    except ValueError:
        pass
    else:
        raise AssertionError("negative execute_limit was accepted")
