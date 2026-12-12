"""Candidate validation, shadow comparison, acceptance, and rollback."""

from __future__ import annotations

import pytest

from ultra_manager.adaptive.controller import AdaptiveController, AdaptiveError
from ultra_manager.adaptive.policy import judge
from ultra_manager.adaptive.rollback import RollbackError, RollbackManager
from ultra_manager.adaptive.validator import validate_changes
from ultra_manager.oku_runtime.identity import configuration_hash


def _config(mode: str = "proposal_only", allow: bool = False) -> dict:
    return {
        "max_queue": 64,
        "memory_budget_bytes": 4096,
        "adaptive": {
            "mode": mode,
            "allow_controlled_apply": allow,
            "min_repeats": 5,
            "max_regression_ratio": 1.5,
            "time_limit_s": 2,
        },
    }


def _limits(**overrides) -> dict:
    values = {
        "max_queue": 64,
        "memory_ceiling_bytes": 4096,
        "available_backends": ("reference",),
        "node_backends": ("reference",),
        "queue_depth": 0,
    }
    values.update(overrides)
    return values


def _sample(**overrides) -> dict:
    values = {
        "baseline_s": [1.0, 1.0, 1.0, 1.0, 1.0],
        "candidate_s": [0.8, 0.8, 0.8, 0.8, 0.8],
        "correct": True,
        "within_memory": True,
        "duration_s": 0.2,
        "node_state": "READY",
        "change_was_measured": True,
        "sample_origin": "kernel",
    }
    values.update(overrides)
    return values


def test_proposal_mode_keeps_predictions_empty():
    controller = AdaptiveController(_config())
    cycle = controller.run({})
    assert cycle["mode"] == "proposal_only"
    assert [item["candidate_id"] for item in cycle["candidates"]] == ["queue", "memory", "compute", "network"]
    assert all(item["expected_effect"]["kind"] == "predicted" for item in cycle["candidates"])
    assert all(item["expected_effect"]["value"] is None for item in cycle["candidates"])
    assert all(item["measured_effect"] is None for item in cycle["candidates"])
    assert all(item["validation_status"] == "not_run" for item in cycle["candidates"])
    assert cycle["experiments"] == []


def test_validator_rejects_unknown_types_ranges_and_missing_backends():
    assert validate_changes({"queue_cap": 8, "external_network": False}, _limits())["ok"] is True
    assert validate_changes({"exec": "print(1)"}, _limits())["ok"] is False
    assert validate_changes({"queue_cap": "8"}, _limits())["ok"] is False
    assert validate_changes({"queue_cap": 128}, _limits())["ok"] is False
    assert validate_changes({"queue_cap": 2}, _limits(queue_depth=4))["ok"] is False
    assert validate_changes({"memory_budget_bytes": 8192}, _limits())["ok"] is False
    assert validate_changes({"kernel_backend": "gpu"}, _limits())["ok"] is False
    assert validate_changes({"kernel_backend": "reference"}, _limits(node_backends=("cpp",)))["ok"] is False
    assert validate_changes({"external_network": True}, _limits())["ok"] is False
    controller = AdaptiveController(_config("validate_only"))
    cycle = controller.run({}, node_backends=("reference",))
    assert cycle["validated_count"] == 4
    assert cycle["experiments"] == []


def test_shadow_mode_records_both_sides_and_does_not_apply():
    controller = AdaptiveController(_config("shadow"))
    before = controller.configuration_hash()
    cycle = controller.run({}, n=32, repeats=5, seed=2)
    assert controller.configuration_hash() == before
    assert cycle["experiments"]
    experiment = cycle["experiments"][0]
    assert experiment["baseline_configuration"]["kernel_backend"] == "reference"
    assert experiment["candidate_metrics"]["forward_s"]["kind"] == "measured"
    assert experiment["baseline_metrics"]["forward_s"]["kind"] == "measured"
    assert experiment["resource_usage"]["note"]
    assert experiment["correctness_checks"]["reversible"]["value"] is True
    assert experiment["execution_duration_s"]["kind"] == "measured"
    assert all(item["decision"] != "accept" for item in cycle["decisions"])
    assert controller.live["external_network"] is False


def test_acceptance_holds_short_samples_and_rejects_incorrect_speedups():
    accepted = judge(_sample(), min_repeats=5, max_regression_ratio=1.5, time_limit_s=2)
    assert accepted["decision"] == "accept"
    held = judge(_sample(baseline_s=[1.0], candidate_s=[0.5]), min_repeats=5, max_regression_ratio=1.5, time_limit_s=2)
    assert held["decision"] == "hold"
    assert held["baseline_performance"]["stdev"] is None
    faster_but_wrong = judge(_sample(correct=False), min_repeats=5, max_regression_ratio=1.5, time_limit_s=2)
    assert faster_but_wrong["decision"] == "reject"
    slow = judge(
        _sample(candidate_s=[2.0, 2.0, 2.0, 2.0, 2.0]),
        min_repeats=5,
        max_regression_ratio=1.5,
        time_limit_s=2,
    )
    assert slow["decision"] == "reject"
    unmeasured = judge(_sample(change_was_measured=False), min_repeats=5, max_regression_ratio=1.5, time_limit_s=2)
    assert unmeasured["decision"] == "hold"
    over_time = judge(_sample(duration_s=5), min_repeats=5, max_regression_ratio=1.5, time_limit_s=2)
    assert over_time["decision"] == "reject"
    over_memory = judge(_sample(within_memory=False), min_repeats=5, max_regression_ratio=1.5, time_limit_s=2)
    assert over_memory["decision"] == "reject"


def test_controlled_apply_is_off_unless_requested_and_can_roll_back(tmp_path):
    locked = AdaptiveController(_config("proposal_only"))
    with pytest.raises(AdaptiveError):
        locked.apply_caller_sample({"queue_cap": 8}, _sample())
    controller = AdaptiveController(_config("controlled_apply", allow=True))
    before = controller.configuration_hash()
    rejected = controller.apply_caller_sample({"memory_budget_bytes": 10**9}, _sample())
    assert rejected["decision"] == "reject"
    assert controller.configuration_hash() == before
    applied = controller.apply_caller_sample({"queue_cap": 8}, _sample())
    assert applied["decision"] == "accept"
    assert applied["applied"] is True
    assert applied["verdict"]["note"] == "caller-supplied samples; not a kernel timing"
    assert applied["verdict"]["baseline_performance"]["sample_origin"] == "caller_supplied"
    assert controller.live["queue_cap"] == 8
    assert controller.configuration_hash() != before
    restored = controller.abort("correctness check failed after apply")
    assert restored["ok"] is True
    assert controller.configuration_hash() == before
    assert controller.rollback.records[-1]["ok"] is True
    history = tmp_path / "history.json"
    controller.history.save(history)
    assert "rollback" in history.read_text(encoding="utf-8")


def test_rollback_failure_stops_the_controller():
    manager = RollbackManager()
    with pytest.raises(RollbackError):
        manager.restore()
    assert manager.halted is True
    with pytest.raises(RollbackError):
        manager.restore()
    controller = AdaptiveController(_config("controlled_apply", allow=True))
    with pytest.raises(AdaptiveError, match="stopped"):
        controller.abort("no snapshot")
    with pytest.raises(AdaptiveError, match="stopped"):
        controller.run({})


def test_configuration_hash_changes_only_when_the_document_changes():
    left = {"queue_cap": 8, "kernel_backend": "reference"}
    right = {"kernel_backend": "reference", "queue_cap": 8}
    assert configuration_hash(left) == configuration_hash(right)
    assert configuration_hash(left) != configuration_hash({"queue_cap": 4, "kernel_backend": "reference"})
