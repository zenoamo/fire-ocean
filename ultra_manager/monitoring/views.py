"""Label distributed, adaptive, and runtime observations.

Callers pass already collected numbers. This module does not sample them.
"""

from __future__ import annotations


def _measured(value: int | float | None, unit: str) -> dict:
    if value is None:
        return {"value": None, "kind": "unavailable", "unit": unit}
    return {"value": value, "kind": "measured", "unit": unit}


def distributed_view(nodes: dict, tasks: dict) -> dict:
    return {"nodes": nodes, "tasks": tasks}


def adaptive_view(cycle: dict | None, verdict: dict | None) -> dict:
    cycle = cycle or {}
    performance = {
        "baseline_performance": None if verdict is None else verdict.get("baseline_performance"),
        "candidate_performance": None if verdict is None else verdict.get("candidate_performance"),
        "measured_improvement": None if verdict is None else verdict.get("measured_improvement"),
        "measurement_variance": None if verdict is None else verdict.get("measurement_variance"),
    }
    return {
        "candidate_count": _measured(cycle.get("candidate_count", 0), "candidates"),
        "validated_count": _measured(cycle.get("validated_count", 0), "candidates"),
        "rejected_count": _measured(cycle.get("rejected_count", 0), "candidates"),
        "accepted_count": _measured(cycle.get("accepted_count", 0), "candidates"),
        "rollback_count": _measured(cycle.get("rollback_count", 0), "rollbacks"),
        **performance,
    }


def runtime_view(*, backend: str | None, execution_time_s: float | None, memory_usage: dict | None, task_count: int, error_count: int) -> dict:
    return {
        "backend": {"value": backend, "kind": "configured" if backend else "unavailable"},
        "execution_time_s": _measured(execution_time_s, "seconds"),
        "memory_usage": memory_usage or {"value": None, "kind": "unavailable", "unit": "bytes", "note": "not sampled"},
        "task_count": _measured(task_count, "tasks"),
        "error_count": _measured(error_count, "errors"),
    }
