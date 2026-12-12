"""Counts of agent states. Values are measured from the current list."""

from __future__ import annotations

from ultra_manager.distributed.agent import NodeAgent


def summarize_nodes(agents: list[NodeAgent]) -> dict:
    states = [agent.state for agent in agents]
    healthy = sum(1 for state in states if state in ("READY", "BUSY"))

    def count(name: str) -> dict:
        return {"value": sum(1 for state in states if state == name), "kind": "measured", "unit": "nodes"}

    return {
        "registered_nodes": {"value": len(agents), "kind": "measured", "unit": "nodes"},
        "healthy_nodes": {"value": healthy, "kind": "measured", "unit": "nodes"},
        "offline_nodes": count("OFFLINE"),
        "stopped_nodes": count("STOPPED"),
        "degraded_nodes": count("DEGRADED"),
    }
