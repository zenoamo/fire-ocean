"""Hand measurements to MDO without rewriting the extraction."""

from __future__ import annotations

import copy

from ultra_manager.mdo.engine import MDOEngine


def observe(run: dict) -> dict:
    elapsed = run.get("processing_time_s", {})
    memory = run.get("memory_usage") or {}
    snapshot = {
        "queue_depth": {"value": 0, "kind": "configured", "unit": "tasks"},
        "message_count": {"value": 0, "kind": "configured", "unit": "messages"},
        "message_bytes": {"value": 0, "kind": "configured", "unit": "bytes"},
        "error_count": {"value": 0 if run.get("ok") else 1, "kind": "measured", "unit": "errors"},
        "rss_bytes": memory if memory.get("kind") in {"measured", "unavailable"} else {"value": None, "kind": "unavailable", "unit": "bytes"},
        "memory_budget_bytes": {"value": None, "kind": "unavailable", "unit": "bytes"},
        "last_forward_s": {
            "value": None,
            "kind": "unavailable",
            "unit": "seconds",
            "note": "perception wall time is not a kernel forward",
        },
        "perception_elapsed_s": elapsed,
    }
    before = copy.deepcopy(run.get("relations", []))
    proposals = [item.to_dict() for item in MDOEngine().propose(snapshot)]
    after = run.get("relations", [])
    if before != after:
        raise RuntimeError("MDO changed extracted relations")
    return {
        "snapshot": snapshot,
        "proposals": proposals,
        "relations_unchanged": True,
        "claimed_improvement": [item["claimed_improvement"] for item in proposals],
    }
