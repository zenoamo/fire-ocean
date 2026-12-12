"""Health from measured node status and error counts."""

from __future__ import annotations


def assess(*, lifecycle: str, node_statuses: list[str], error_count: int) -> dict:
    failed_nodes = [status for status in node_statuses if status == "failed"]
    if lifecycle == "failed":
        status = "failed"
    elif failed_nodes or error_count:
        status = "degraded"
    elif lifecycle != "running":
        status = "stopped" if lifecycle in ("stopped", "created") else lifecycle
    else:
        status = "ok"
    return {
        "status": status,
        "lifecycle": lifecycle,
        "failed_node_count": {"value": len(failed_nodes), "kind": "measured", "unit": "nodes"},
        "error_count": {"value": error_count, "kind": "measured", "unit": "errors"},
    }
