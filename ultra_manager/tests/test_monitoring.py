"""Measured samples stay labeled, and missing samplers stay unavailable."""

from __future__ import annotations

from ultra_manager.monitoring.health import assess
from ultra_manager.monitoring.metrics import MetricLog


def test_snapshot_separates_measured_configured_and_unavailable():
    log = MetricLog()
    snapshot = log.snapshot(queue_depth=3, message_count=4, message_bytes=80, memory_budget_bytes=100)
    assert snapshot["queue_depth"]["kind"] == "measured"
    assert snapshot["queue_depth"]["value"] == 3
    assert snapshot["message_bytes"]["kind"] == "measured"
    assert snapshot["memory_budget_bytes"]["kind"] == "configured"
    assert snapshot["last_forward_s"]["kind"] == "unavailable"
    rss_kind = snapshot["rss_bytes"]["kind"]
    assert rss_kind in ("measured", "unavailable")
    if rss_kind == "measured":
        assert snapshot["rss_bytes"]["value"] > 0
        assert "not an exact peak" in snapshot["rss_bytes"]["note"]
    log.note_forward(0.01)
    log.error("runtime")
    again = log.snapshot(queue_depth=0, message_count=4, message_bytes=80, memory_budget_bytes=100)
    assert again["last_forward_s"]["kind"] == "measured"
    assert again["error_count"]["value"] == 1


def test_health_follows_failures_without_inventing_a_cause():
    quiet = assess(lifecycle="running", node_statuses=["ready"], error_count=0)
    assert quiet["status"] == "ok"
    degraded = assess(lifecycle="running", node_statuses=["failed"], error_count=0)
    assert degraded["status"] == "degraded"
    assert degraded["failed_node_count"]["kind"] == "measured"
    errored = assess(lifecycle="running", node_statuses=["ready"], error_count=2)
    assert errored["status"] == "degraded"
    assert assess(lifecycle="failed", node_statuses=[], error_count=0)["status"] == "failed"
