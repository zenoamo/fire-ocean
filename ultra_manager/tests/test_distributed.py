"""Node agents, transports, dispatch, aggregation, and recovery."""

from __future__ import annotations

import json
import socket
import sys

import pytest

from ultra_manager.distributed.agent import NodeAgent
from ultra_manager.distributed.coordinator import DistributedCoordinator
from ultra_manager.distributed.dispatcher import DuplicateTask
from ultra_manager.distributed.protocol import DistributedProtocolError, decode_message, encode_message
from ultra_manager.distributed.result_aggregator import AggregateError, ResultAggregator
from ultra_manager.distributed.transport import InProcessTransport, LocalProcessTransport, TCPTransport, TransportClosed
from ultra_manager.oku_runtime.checkpoint import CheckpointError, load_task_checkpoint, save_task_checkpoint


def _result(task_id: str, *, mismatch: int = 0, seconds: float = 0.01) -> dict:
    return {
        "task_id": task_id,
        "node_id": "n",
        "numeric_mismatch_vs_reference": {"value": mismatch, "kind": "measured", "unit": "elements"},
        "reversible": {"value": mismatch == 0, "kind": "measured"},
        "forward_s": {"value": seconds, "kind": "measured", "unit": "seconds"},
    }


def test_agent_reports_state_and_runs_one_mix():
    agent = NodeAgent("node-a")
    assert agent.state == "STARTING"
    agent.ready()
    pulse = agent.heartbeat()
    assert pulse["state"] == "READY"
    described = agent.describe()
    assert described["running_tasks"]["kind"] == "measured"
    assert "reference" in described["backends"]
    raw = encode_message("task", "manager", "node-a", {"task_id": "t", "n": 8, "seed": 1})
    body = agent.handle(decode_message(raw))
    assert body["reversible"]["value"] is True
    assert body["numeric_mismatch_vs_reference"]["value"] == 0
    assert body["forward_s"]["kind"] == "measured"
    assert agent.state == "READY"
    assert agent.completed_tasks == 1
    agent.stop()
    assert agent.state == "STOPPED"
    with pytest.raises(RuntimeError):
        agent.heartbeat()


def test_inprocess_transport_rejects_a_bad_message():
    transport = InProcessTransport()
    with pytest.raises(DistributedProtocolError):
        transport.request(b"not-json", lambda message: message)
    raw = encode_message("task", "manager", "node-a", {"n": 4, "seed": 1, "task_id": "t"})
    agent = NodeAgent("node-a")
    agent.ready()
    body = transport.request(raw, agent.handle)
    assert body["exact"] is True
    assert transport.sent == 1


def test_message_version_size_and_nan_are_rejected():
    document = json.loads(encode_message("task", "a", "b", {"n": 1}))
    document["version"] = 0
    with pytest.raises(DistributedProtocolError):
        decode_message(json.dumps(document).encode("utf-8"))
    with pytest.raises(DistributedProtocolError):
        encode_message("task", "a", "b", {"blob": "x" * 2_000_000})
    document["version"] = 1
    document["payload"] = {"x": float("nan")}
    with pytest.raises(DistributedProtocolError):
        decode_message(json.dumps(document).encode("utf-8"))


def test_tcp_stays_closed_unless_enabled_and_loopback(monkeypatch):
    def fail_open(*_args, **_kwargs):
        raise AssertionError("a socket was opened")

    monkeypatch.setattr(socket, "create_connection", fail_open)
    raw = encode_message("task", "manager", "worker", {"n": 1, "task_id": "t"})
    disabled = TCPTransport(enabled=False, allowlist=("127.0.0.1",), external_network=False, timeout_s=0.2)
    with pytest.raises(TransportClosed):
        disabled.request("127.0.0.1", 9, raw)
    blocked = TCPTransport(enabled=True, allowlist=("127.0.0.1", "8.8.8.8"), external_network=False, timeout_s=0.2)
    with pytest.raises(DistributedProtocolError):
        blocked.request("8.8.8.8", 9, raw)


def test_tcp_loopback_roundtrip():
    tcp = TCPTransport(enabled=True, allowlist=("127.0.0.1",), external_network=False, timeout_s=2)
    agent = NodeAgent("tcp-worker")
    agent.ready()
    _host, port = tcp.serve_one(agent.handle)
    raw = encode_message("task", "manager", "tcp-worker", {"task_id": "tcp", "n": 8, "seed": 2})
    reply = tcp.request("127.0.0.1", port, raw)
    assert reply["payload"]["reversible"]["value"] is True
    assert reply["payload"]["node_id"] == "tcp-worker"


def test_process_worker_and_closed_pipe():
    transport = LocalProcessTransport(timeout_s=5)
    transport.start()
    try:
        raw = encode_message("task", "manager", "process-worker", {"task_id": "p", "n": 8, "seed": 3})
        reply = transport.request(raw)
    finally:
        transport.stop()
    assert reply["payload"]["backend"] == "reference"
    assert reply["payload"]["reversible"]["value"] is True
    with pytest.raises(TransportClosed):
        transport.request(raw)


def test_process_timeout_does_not_hang():
    transport = LocalProcessTransport(timeout_s=0.3, argv=[sys.executable, "-c", "import time; time.sleep(30)"])
    transport.start()
    try:
        raw = encode_message("task", "manager", "worker", {"task_id": "slow", "n": 4, "seed": 1})
        with pytest.raises(TransportClosed, match="timed out"):
            transport.request(raw)
    finally:
        transport.stop()


def test_dispatcher_prevents_a_second_execution_and_retries_only_unstarted_work():
    coord = DistributedCoordinator({"distributed": {"heartbeat_timeout_s": 5, "max_retries": 1}})
    first = coord.add_agent("a")
    second = coord.add_agent("b")
    done = coord.submit_inprocess("once", {"n": 4, "seed": 1})
    assert done["state"] == "COMPLETED"
    with pytest.raises(DuplicateTask):
        coord.submit_inprocess("once", {"n": 4, "seed": 9})
    assert first.completed_tasks == 1
    coord.dispatcher.submit("move", {"n": 4, "seed": 1})
    assigned = coord.dispatcher.assign("move", coord.agents)
    assert assigned.node_id == "a"
    assert assigned.started is False
    first.last_heartbeat = 0
    second.last_heartbeat = 100
    events = coord.recovery.sweep(coord.agents, now=10)
    moved = coord.dispatcher.get("move")
    assert moved.state == "RETRYING"
    assert any(event["action"] == "retry" for event in events)
    again = coord.dispatcher.assign("move", coord.agents)
    assert again.node_id == "b"
    assert first.completed_tasks == 1


def test_started_work_without_a_result_is_not_retried():
    coord = DistributedCoordinator({"distributed": {"heartbeat_timeout_s": 5, "max_retries": 1}})
    agent = coord.add_agent("a")
    coord.dispatcher.submit("unknown", {"n": 4, "seed": 1}, idempotent=True)
    coord.dispatcher.assign("unknown", coord.agents)
    coord.dispatcher.mark_running("unknown")
    agent.last_heartbeat = 0
    coord.recovery.sweep(coord.agents, now=10)
    task = coord.dispatcher.get("unknown")
    assert task.state == "FAILED"
    assert "indeterminate" in task.error
    decision = coord.dispatcher.review_for_retry("unknown")
    assert decision.action == "indeterminate"
    assert agent.completed_tasks == 0


def test_stopped_node_fails_the_task_without_killing_the_coordinator():
    coord = DistributedCoordinator({})
    agent = coord.add_agent("gone")
    agent.stop()
    failed = coord.submit_inprocess("x", {"n": 4, "seed": 1})
    assert failed["state"] == "FAILED"
    coord.add_agent("next")
    done = coord.submit_inprocess("y", {"n": 4, "seed": 1})
    assert done["state"] == "COMPLETED"


def test_aggregator_detects_duplicates_missing_and_exact_mismatch(tmp_path):
    aggregator = ResultAggregator(expected={"a", "b"})
    aggregator.add(_result("a", seconds=0.2))
    aggregator.add(_result("b", seconds=0.1))
    assert aggregator.missing() == []
    assert aggregator.exact_ok() is True
    summary = aggregator.timing_summary()
    assert summary["count"] == 2
    assert summary["stdev"] is not None
    assert summary["note"] == "descriptive statistics; not a significance test"
    with pytest.raises(AggregateError, match="duplicate"):
        aggregator.add(_result("a"))
    partial = ResultAggregator(expected={"a", "missing"})
    partial.add(_result("a", mismatch=1))
    assert partial.missing() == ["missing"]
    assert partial.exact_ok() is False
    single = ResultAggregator(expected={"only"})
    single.add(_result("only"))
    assert single.timing_summary()["stdev"] is None
    path = tmp_path / "aggregate.json"
    path.write_text(json.dumps(aggregator.to_dict(), sort_keys=True), encoding="utf-8")
    again = json.loads(path.read_text(encoding="utf-8"))
    assert list(again["results"]) == ["a", "b"]


def test_checkpoint_v2_refuses_incomplete_and_tampered_files(tmp_path):
    payload = {
        "checkpoint_id": "cp",
        "task_id": "task",
        "node_id": "node",
        "configuration_hash": "hash",
        "kernel_backend": "reference",
        "execution_state": "completed",
        "input_hash": "input",
        "result_hash": "result",
        "timestamp": "2026-12-12T00:00:00Z",
        "format_version": 2,
    }
    path = tmp_path / "task.json"
    save_task_checkpoint(path, payload)
    loaded = load_task_checkpoint(path)
    assert loaded["task_id"] == "task"
    incomplete = dict(payload)
    incomplete["execution_state"] = "running"
    running = tmp_path / "running.json"
    save_task_checkpoint(running, incomplete)
    with pytest.raises(CheckpointError, match="incomplete"):
        load_task_checkpoint(running)
    missing = dict(payload)
    del missing["result_hash"]
    with pytest.raises(CheckpointError, match="incomplete"):
        save_task_checkpoint(tmp_path / "missing.json", missing)
    document = json.loads(path.read_text(encoding="utf-8"))
    document["payload"]["result_hash"] = "changed"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(CheckpointError, match="sha256"):
        load_task_checkpoint(path)
