"""Text becomes a graph, and adapters do not change the source systems."""

from __future__ import annotations

import ast
from pathlib import Path

from ultra_manager import UltraManager
from ultra_manager.oku_runtime.scheduler import Scheduler
from ultra_manager.perception.adapters.fire_ocean_adapter import to_relation_graph
from ultra_manager.perception.adapters.mdo_adapter import observe
from ultra_manager.perception.adapters.oku_runtime_adapter import run_job
from ultra_manager.perception.pipeline.orchestrator import PerceptionOrchestrator
from fire_ocean.reservoir import ReversibleChaosReservoir


def test_text_becomes_symbols_and_a_graph():
    run = PerceptionOrchestrator().run_text(
        "ミナは神戸に住み、青葉大学に所属する。",
        source_id="integration",
    )
    payload = run.to_dict()
    assert payload["ok"]
    assert payload["features"]["embedding_model"] is None
    assert {item["kind"] for item in payload["symbols"]} >= {"Entity", "Relation"}
    assert payload["graph"]["format_version"] == 1
    assert payload["relations"][0]["provenance"]["source_id"] == "integration"
    assert payload["validation"]["ok"] is True


def test_conflict_is_kept_and_revision_can_be_compared():
    run = PerceptionOrchestrator().run_text(
        "試料Dの温度は18度である。試料Dの温度は40度である。",
        source_id="conflict",
    ).to_dict()
    assert run["validation"]["ok"] is False
    assert run["validation"]["problems"][0]["category"] == "Attribute Mismatch"
    assert len(run["attributes"]) == 2


def test_sensor_events_do_not_claim_causes(tmp_path):
    from ultra_manager.perception.ingestion.sensor.loader import load_sensor_file

    document = load_sensor_file(
        Path(__file__).resolve().parents[1] / "fixtures" / "sensor.csv",
        max_bytes=100000,
    )
    assert document.metadata["points"]
    assert all(point["confirmed_anomaly"] is False for point in document.metadata["points"])


def test_fire_ocean_adapter_builds_a_new_graph_and_leaves_the_reservoir_alone():
    source = Path(__file__).resolve().parents[4] / "fire_ocean" / "reservoir.py"
    original = source.read_bytes()
    run = PerceptionOrchestrator().run_text("基板Aは筐体Bの内部に存在する。", source_id="hand").to_dict()
    handed = to_relation_graph(run)
    assert handed["causal_claim"] is False
    assert handed["triples"][0]["inferred"] is True
    assert ("基板A", "located_inside", "筐体B") in handed["graph"]._triples
    assert source.read_bytes() == original
    assert ReversibleChaosReservoir.__name__ == "ReversibleChaosReservoir"


def test_runtime_and_mdo_adapters_keep_the_extraction():
    scheduler = Scheduler()
    job = run_job("大阪は都市である。", job_id="job-1", source_id="batch", scheduler=scheduler, config={"batch_chars": 1000})
    assert job["ok"] is True
    assert job["parts"] == 1
    assert scheduler.running() == ()
    longer = run_job("大阪は都市である。", job_id="job-2", config={"batch_chars": 4})
    assert longer["parts"] > 1
    observed = observe(job["runs"][0])
    assert observed["relations_unchanged"] is True
    assert observed["claimed_improvement"] == [None, None, None, None]
    assert observed["snapshot"]["last_forward_s"]["kind"] == "unavailable"


def test_manager_perceive_does_not_change_the_default_mode():
    manager = UltraManager.from_default()
    manager.start()
    try:
        before = manager.config["mdo"]["mode"]
        result = manager.coordinator.perceive("大阪は都市である。", source_id="manager")
        assert result["ok"] is True
        assert result["entities"][0]["normalized_name"] == "大阪"
        assert manager.config["mdo"]["mode"] == before == "proposal_only"
        assert manager.config["adaptive"]["mode"] == "proposal_only"
        assert manager.config["distributed"]["tcp_enabled"] is False
    finally:
        manager.stop()


def test_perception_package_has_no_import_cycle():
    root = Path(__file__).resolve().parents[3]
    graph = {}
    for path in (root / "perception").rglob("*.py"):
        relative = path.relative_to(root).with_suffix("")
        parts = [part for part in relative.parts if part != "__init__"]
        name = "ultra_manager." + ".".join(parts)
        imported = set()
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name for alias in node.names if alias.name.startswith("ultra_manager"))
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("ultra_manager"):
                imported.add(node.module)
        graph[name] = imported
    visiting = set()

    def visit(name, stack):
        if name in visiting:
            raise AssertionError("import cycle: " + " -> ".join(stack + [name]))
        visiting.add(name)
        for target in graph.get(name, ()):
            if target in graph:
                visit(target, stack + [name])
        visiting.remove(name)

    for name in graph:
        visit(name, [])
