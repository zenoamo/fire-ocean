"""Manager, agents, adaptive control, and the safe benchmark suite."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

from ultra_manager import UltraManager
from ultra_manager.benchmarks.suite import run_suite
from ultra_manager.core.manager import ConfigError
from ultra_manager.distributed.dispatcher import DuplicateTask
from ultra_manager.oku_kernels.reference.mix import KernelInputError


def test_manager_distribute_and_proposal_cycle_keep_the_default_mode(started: UltraManager):
    started.coordinator.distributed.add_agent("agent-a")
    started.coordinator.distributed.add_agent("agent-b")
    task = started.coordinator.distributed.submit_inprocess("dist-1", {"n": 16, "seed": 4})
    assert task["state"] == "COMPLETED"
    assert task["result"]["node_id"] == "agent-a"
    assert task["result"]["reversible"]["value"] is True
    local = started.submit("reversible_mix", {"n": 16, "seed": 4}, task_id="local-1")
    assert local["status"] == "succeeded"
    assert local["result"]["configuration_hash"]
    assert len(local["result"]["configuration_hash"]) == 64
    cycle = started.coordinator.adapt(started.metrics())
    assert cycle["mode"] == "proposal_only"
    assert cycle["accepted_count"] == 0
    assert started.coordinator.adaptive.live["kernel_backend"] == "reference"
    view = started.coordinator.observability()
    assert view["distributed"]["nodes"]["registered_nodes"]["value"] == 2
    assert view["runtime"]["backend"]["value"] == "reference"
    assert view["runtime"]["memory_usage"]["kind"] in ("measured", "unavailable")
    assert "exact peak" not in str(view["runtime"]["memory_usage"].get("note", "")) or "not an exact peak" in view["runtime"]["memory_usage"]["note"]


def test_import_graph_has_no_cycle():
    root = Path(__file__).resolve().parents[1]
    graph: dict[str, set[str]] = {}
    for path in root.rglob("*.py"):
        relative = path.relative_to(root).with_suffix("")
        parts = list(relative.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        name = "ultra_manager." + ".".join(parts) if parts else "ultra_manager"
        imported: set[str] = set()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            module = None
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names if alias.name.startswith("ultra_manager"))
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("ultra_manager"):
                module = node.module
                imported.add(module)
        graph[name] = imported
    known = set(graph)
    visiting: set[str] = set()
    visited: set[str] = set()

    def visit(name: str, stack: list[str]) -> None:
        if name in visited or name not in known:
            return
        if name in visiting:
            raise AssertionError("import cycle: " + " -> ".join(stack + [name]))
        visiting.add(name)
        for target in sorted(graph.get(name, ())):
            if target in known:
                visit(target, stack + [name])
        visiting.remove(name)
        visited.add(name)

    for name in sorted(known):
        visit(name, [])


def test_controlled_apply_requires_an_explicit_flag():
    with pytest.raises(ConfigError, match="allow_controlled_apply"):
        UltraManager.from_default({"adaptive": {"mode": "controlled_apply"}})


def test_node_failure_recovery_and_duplicate_dispatch():
    manager = UltraManager.from_default()
    manager.start()
    try:
        cluster = manager.coordinator.distributed
        cluster.add_agent("a")
        cluster.add_agent("b")
        cluster.dispatcher.submit("lost", {"n": 4, "seed": 1}, idempotent=True)
        cluster.dispatcher.assign("lost", cluster.agents)
        cluster.dispatcher.mark_running("lost")
        cluster.agents[0].last_heartbeat = 0
        cluster.agents[1].last_heartbeat = 100
        events = cluster.recovery.sweep(cluster.agents, now=10)
        assert any(event["action"] == "indeterminate" for event in events)
        assert cluster.dispatcher.get("lost").state == "FAILED"
        done = cluster.submit_inprocess("kept", {"n": 8, "seed": 2})
        assert done["state"] == "COMPLETED"
        with pytest.raises(DuplicateTask):
            cluster.submit_inprocess("kept", {"n": 8, "seed": 3})
        assert cluster.agents[1].completed_tasks == 1
    finally:
        manager.stop()


def test_runtime_exception_and_missing_backend_leave_the_manager_running(started: UltraManager):
    unknown = started.submit("not-a-kernel", {"n": 4, "seed": 1}, task_id="bad-op")
    assert unknown["status"] == "failed"
    missing = started.submit("reversible_mix", {"n": 4, "seed": 1, "backend": "missing"}, task_id="bad-backend")
    assert missing["status"] == "failed"
    assert started.state == "running"


def test_bad_checkpoint_and_kernel_input_are_rejected(started: UltraManager, tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(Exception):
        started.restore(path)
    assert started.state == "running"
    with pytest.raises(KernelInputError):
        from ultra_manager.oku_kernels.reference.mix import random_state

        random_state(0, 1)


def test_benchmark_suite_covers_the_required_scenarios(tmp_path):
    document = run_suite(tmp_path / "benchmark.json")
    names = [item["name"] for item in document["scenarios"]]
    assert names == [
        "single_process",
        "multiple_processes",
        "two_agents",
        "node_stop",
        "communication_timeout",
        "task_retry",
        "duplicate_task_id",
        "mdo_candidates",
        "candidate_validator",
        "shadow_mode",
        "controlled_apply",
        "rollback",
        "checkpoint_restore",
    ]
    failed = [item for item in document["scenarios"] if not item["ok"]]
    assert not failed
    assert document["tcp_enabled"] is False
    assert document["external_network"] is False
    mix = document["scenarios"][0]["detail"]["repeat_summary"]
    assert mix["count"] == 5
    assert mix["stdev"] is not None
    assert "significance" not in mix["median"].__class__.__name__
    shadow = next(item for item in document["scenarios"] if item["name"] == "shadow_mode")
    assert shadow["detail"]["duration_s"]["kind"] == "measured"
    controlled = next(item for item in document["scenarios"] if item["name"] == "controlled_apply")
    assert controlled["detail"]["sample_origin"] == "caller_supplied"
