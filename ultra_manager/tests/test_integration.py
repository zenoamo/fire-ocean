"""One manager run, plus the failure cases that must not kill the process."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from ultra_manager import UltraManager
from ultra_manager.core.manager import ConfigError
from ultra_manager.oku_runtime.checkpoint import CheckpointError
from ultra_manager.tasks.dispatcher import DuplicateTaskError


def test_submit_runs_the_full_local_path(started: UltraManager):
    task = started.submit("reversible_mix", {"n": 32, "seed": 4}, task_id="mix-1")
    assert task["status"] == "succeeded"
    assert task["node_id"] == "worker-a"
    result = task["result"]
    assert result["backend"] == "reference"
    assert result["reversible"]["value"] is True
    assert result["numeric_mismatch_vs_reference"]["value"] == 0
    assert result["forward_s"]["kind"] == "measured"
    assert result["validation"]["applied"] is False
    assert [item["proposal_id"] for item in result["proposals"]] == ["queue", "memory", "compute", "network"]
    assert all(item["claimed_improvement"] is None for item in result["proposals"])
    assert started.coordinator.transport.sent >= 2
    assert started.metrics()["feedback_count"]["value"] == 1
    assert started.health()["status"] == "ok"
    assert started.config["external_network"] is False


def test_stopped_node_fails_the_task_and_leaves_the_manager_running(started: UltraManager):
    started.stop_node("worker-a")
    task = started.submit("reversible_mix", {"n": 4, "seed": 0}, task_id="stopped")
    assert task["status"] == "failed"
    assert "no ready node" in task["error"]
    assert started.state == "running"
    assert started.health()["status"] == "degraded"


def test_closed_transport_is_a_task_failure(started: UltraManager):
    started.coordinator.transport.close()
    task = started.submit("reversible_mix", {"n": 4, "seed": 0}, task_id="closed")
    assert task["status"] == "failed"
    assert "closed" in task["error"]
    assert started.state == "running"


def test_unknown_op_bad_backend_and_memory_budget(tmp_path):
    manager = UltraManager.from_default({"memory_budget_bytes": 64, "max_elements": 1000})
    manager.start()
    manager.register_node("worker-a")
    unknown = manager.submit("not-an-op", {"n": 4, "seed": 0}, task_id="bad-op")
    assert unknown["status"] == "failed"
    assert "unknown op" in unknown["error"]
    missing = manager.submit("reversible_mix", {"n": 4, "seed": 0, "backend": "missing"}, task_id="bad-backend")
    assert missing["status"] == "failed"
    assert "unavailable" in missing["error"] or "missing" in missing["error"]
    tight = manager.submit("reversible_mix", {"n": 8, "seed": 0}, task_id="tight")
    assert tight["status"] == "failed"
    assert "budget" in tight["error"]
    assert manager.state == "running"
    path = tmp_path / "ckpt.json"
    wide = UltraManager.from_default()
    wide.start()
    wide.register_node("worker-a")
    saved = wide.submit(
        "reversible_mix",
        {"n": 8, "seed": 2, "checkpoint": str(path)},
        task_id="saved",
    )
    assert saved["status"] == "succeeded"
    assert wide.restore(path)["n"] == 8
    document = json.loads(path.read_text(encoding="utf-8"))
    document["payload"]["n"] = 99
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(CheckpointError):
        wide.restore(path)
    assert wide.state == "running"
    with pytest.raises(DuplicateTaskError):
        wide.submit("reversible_mix", {"n": 8, "seed": 2}, task_id="saved")
    wide.stop()
    manager.stop()


def test_modules_do_not_import_each_others_layers():
    root = Path(__file__).resolve().parents[1]
    forbidden = {
        "communication": (
            "ultra_manager.nodes",
            "ultra_manager.tasks",
            "ultra_manager.mdo",
            "ultra_manager.oku_runtime",
            "ultra_manager.oku_kernels",
            "ultra_manager.core",
            "ultra_manager.monitoring",
            "fire_ocean",
        ),
        "nodes": (
            "ultra_manager.tasks",
            "ultra_manager.mdo",
            "ultra_manager.oku_runtime",
            "ultra_manager.core",
            "ultra_manager.communication",
            "fire_ocean",
        ),
        "tasks": (
            "ultra_manager.mdo",
            "ultra_manager.oku_runtime",
            "ultra_manager.core",
            "ultra_manager.communication",
            "ultra_manager.monitoring",
            "fire_ocean",
        ),
        "mdo": (
            "ultra_manager.oku_runtime",
            "ultra_manager.core",
            "ultra_manager.communication",
            "ultra_manager.nodes",
            "ultra_manager.tasks",
            "ultra_manager.oku_kernels",
            "fire_ocean",
        ),
        "oku_kernels": (
            "ultra_manager.core",
            "ultra_manager.mdo",
            "ultra_manager.oku_runtime",
            "ultra_manager.communication",
            "fire_ocean",
        ),
        "oku_runtime": (
            "ultra_manager.core",
            "ultra_manager.communication",
            "ultra_manager.nodes",
            "ultra_manager.tasks",
            "ultra_manager.mdo.engine",
            "ultra_manager.mdo.optimizer",
            "fire_ocean",
        ),
        "monitoring": (
            "ultra_manager.core",
            "ultra_manager.oku_runtime",
            "ultra_manager.mdo",
            "ultra_manager.communication",
            "fire_ocean",
        ),
        "distributed": (
            "ultra_manager.core",
            "ultra_manager.adaptive",
            "ultra_manager.mdo",
            "ultra_manager.communication",
            "ultra_manager.nodes",
            "ultra_manager.tasks",
            "ultra_manager.monitoring",
            "fire_ocean",
        ),
        "adaptive": (
            "ultra_manager.core",
            "ultra_manager.distributed",
            "ultra_manager.communication",
            "ultra_manager.nodes",
            "ultra_manager.tasks",
            "ultra_manager.monitoring",
            "fire_ocean",
        ),
    }
    for package, banned in forbidden.items():
        for path in (root / package).rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            modules: list[str] = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    modules.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules.append(node.module)
            for module in modules:
                assert not module.startswith(banned), f"{path.name} imports {module}"


def test_bad_config_file(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("{", encoding="utf-8")
    with pytest.raises(ConfigError):
        UltraManager.from_default(path=path)
