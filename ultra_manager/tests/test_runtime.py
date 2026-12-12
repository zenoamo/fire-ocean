"""Runtime validation, budget, checkpoint, and one reference execution."""

from __future__ import annotations

import json

import pytest

from ultra_manager.mdo.delta import Delta, Proposal
from ultra_manager.mdo.engine import MDOEngine
from ultra_manager.oku_kernels.loader import BackendUnavailable
from ultra_manager.oku_runtime.checkpoint import CheckpointError
from ultra_manager.oku_runtime.executor import Executor, InputError
from ultra_manager.oku_runtime.memory import BudgetExceeded
from ultra_manager.oku_runtime.scheduler import DuplicateExecution, Scheduler
from ultra_manager.tests.test_mdo import _snapshot


def _executor(**overrides) -> Executor:
    values = {
        "memory_budget_bytes": 4096,
        "max_elements": 128,
        "kernel_order": ["reference"],
        "max_queue": 64,
    }
    values.update(overrides)
    return Executor(**values)


def test_validation_rejects_an_external_network_delta_and_can_apply_a_cap():
    executor = _executor()
    unsafe = Proposal(
        "bad-net",
        "proposal_only",
        (Delta("network", "enable_external", True, "external"),),
        "open a socket",
        (),
        (),
        None,
    )
    rejected = executor.validate([unsafe])
    assert rejected["applied"] is False
    assert rejected["rejected"][0]["reasons"]
    proposals = MDOEngine().propose(_snapshot(**{
        "queue_depth": {"value": 20, "kind": "measured", "unit": "tasks"},
    }))
    accepted = executor.validate(proposals)
    assert accepted["rejected"] == []
    seen: list[int] = []
    idle = executor.apply(accepted, enabled=False, on_queue_cap=seen.append)
    assert idle["applied"] is False
    assert seen == []
    applied = executor.apply(accepted, enabled=True, on_queue_cap=seen.append)
    assert applied["applied"] is True
    assert seen == [8]


def test_budget_input_and_duplicate_job():
    executor = _executor(memory_budget_bytes=32)
    with pytest.raises(BudgetExceeded):
        executor.execute(task_id="job", n=8, seed=0, backend=None, check_reverse=True, checkpoint_path=None)
    executor.memory.limit_bytes = 4096
    with pytest.raises(InputError):
        executor.execute(task_id="job", n=0, seed=0, backend=None, check_reverse=True, checkpoint_path=None)
    with pytest.raises(BackendUnavailable):
        executor.execute(task_id="job", n=4, seed=0, backend="missing", check_reverse=True, checkpoint_path=None)
    scheduler = Scheduler()
    scheduler.begin("job")
    with pytest.raises(DuplicateExecution):
        scheduler.begin("job")
    scheduler.end("job")


def test_reference_execution_and_corrupt_checkpoint(tmp_path):
    executor = _executor()
    path = tmp_path / "state.json"
    result = executor.execute(
        task_id="job-1",
        n=16,
        seed=3,
        backend="reference",
        check_reverse=True,
        checkpoint_path=path,
    )
    assert result["forward_s"]["kind"] == "measured"
    assert result["elements_per_s"]["kind"] == "derived"
    assert result["estimated_operand_bytes"]["kind"] == "estimated"
    assert result["numeric_mismatch_vs_reference"]["value"] == 0
    assert result["reversible"]["value"] is True
    restored = executor.restore(path)
    assert restored["task_id"] == "job-1"
    document = json.loads(path.read_text(encoding="utf-8"))
    document["sha256"] = "0" * 64
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(CheckpointError, match="sha256"):
        executor.restore(path)
