"""Reject candidate settings that the runtime is not allowed to apply."""

from __future__ import annotations


ALLOWED_TYPES = {
    "queue_cap": int,
    "memory_budget_bytes": int,
    "kernel_backend": str,
    "external_network": bool,
}


def validate_changes(changes: dict, limits: dict) -> dict:
    if not isinstance(changes, dict):
        return {"ok": False, "errors": ["proposed changes must be an object"]}
    errors: list[str] = []
    for key in changes:
        if key not in ALLOWED_TYPES:
            errors.append(f"unknown setting {key}")
    if errors:
        return {"ok": False, "errors": errors}
    queue_depth = int(limits.get("queue_depth", 0))
    max_queue = int(limits["max_queue"])
    ceiling = int(limits["memory_ceiling_bytes"])
    available = tuple(limits["available_backends"])
    node_backends = tuple(limits.get("node_backends", available))
    if "queue_cap" in changes:
        value = changes["queue_cap"]
        if isinstance(value, bool) or not isinstance(value, int):
            errors.append("queue_cap must be an integer")
        elif value < 1 or value > max_queue or value < queue_depth:
            errors.append("queue_cap is outside the allowed range")
    if "memory_budget_bytes" in changes:
        value = changes["memory_budget_bytes"]
        if isinstance(value, bool) or not isinstance(value, int):
            errors.append("memory_budget_bytes must be an integer")
        elif value < 1 or value > ceiling:
            errors.append("memory_budget_bytes exceeds the ceiling")
    if "kernel_backend" in changes:
        value = changes["kernel_backend"]
        if not isinstance(value, str):
            errors.append("kernel_backend must be a string")
        elif value not in available:
            errors.append("kernel backend is not available")
        elif value not in node_backends:
            errors.append("node does not provide the kernel backend")
    if "external_network" in changes and changes["external_network"] is not False:
        errors.append("external_network must stay false")
    return {"ok": not errors, "errors": errors}
