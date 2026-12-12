"""Registration and heartbeat failure."""

from __future__ import annotations

import pytest

from ultra_manager.nodes.heartbeat import HeartbeatMonitor
from ultra_manager.nodes.registry import NodeError, Registry


def test_register_and_reject_duplicates():
    registry = Registry()
    node = registry.register("n1", role="worker", capabilities=["reference"])
    assert node.status == "starting"
    with pytest.raises(NodeError, match="already registered"):
        registry.register("n1", role="worker")
    with pytest.raises(NodeError, match="unknown"):
        registry.get("missing")


def test_missed_heartbeat_fails_and_a_new_pulse_recovers():
    registry = Registry()
    registry.register("n1", role="worker")
    monitor = HeartbeatMonitor(registry, timeout_s=5)
    monitor.pulse("n1", now=10)
    assert registry.get("n1").status == "ready"
    assert monitor.sweep(now=15) == []
    assert monitor.sweep(now=15.1) == ["n1"]
    assert registry.get("n1").status == "failed"
    monitor.pulse("n1", now=20)
    assert registry.get("n1").status == "ready"


def test_stopped_node_is_not_failed_by_sweep_or_pulse():
    registry = Registry()
    registry.register("n1", role="worker")
    monitor = HeartbeatMonitor(registry, timeout_s=1)
    monitor.pulse("n1", now=0)
    registry.set_status("n1", "stopped")
    assert monitor.sweep(now=100) == []
    assert registry.get("n1").status == "stopped"
    with pytest.raises(NodeError, match="stopped"):
        monitor.pulse("n1", now=101)
