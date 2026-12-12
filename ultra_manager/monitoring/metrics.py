"""Append-only metric samples with an explicit kind."""

from __future__ import annotations

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


class MetricLog:
    def __init__(self) -> None:
        self.error_count = 0
        self.feedback_count = 0
        self.last_forward_s: float | None = None
        self.events: list[dict] = []

    def error(self, code: str) -> None:
        self.error_count += 1
        self.events.append({"code": code, "kind": "measured"})

    def note_forward(self, elapsed_s: float) -> None:
        self.last_forward_s = elapsed_s
        self.events.append({"code": "forward", "value": elapsed_s, "kind": "measured", "unit": "seconds"})

    def note_feedback(self) -> None:
        self.feedback_count += 1

    def rss(self) -> dict:
        if psutil is None:
            return {"value": None, "kind": "unavailable", "unit": "bytes", "note": "psutil is not installed"}
        return {
            "value": int(psutil.Process().memory_info().rss),
            "kind": "measured",
            "unit": "bytes",
            "note": "process RSS sample, not an exact peak",
        }

    def snapshot(self, *, queue_depth: int, message_count: int, message_bytes: int, memory_budget_bytes: int) -> dict:
        return {
            "queue_depth": {"value": queue_depth, "kind": "measured", "unit": "tasks"},
            "message_count": {"value": message_count, "kind": "measured", "unit": "messages"},
            "message_bytes": {"value": message_bytes, "kind": "measured", "unit": "bytes"},
            "error_count": {"value": self.error_count, "kind": "measured", "unit": "errors"},
            "rss_bytes": self.rss(),
            "memory_budget_bytes": {"value": memory_budget_bytes, "kind": "configured", "unit": "bytes"},
            "last_forward_s": {
                "value": self.last_forward_s,
                "kind": "measured" if self.last_forward_s is not None else "unavailable",
                "unit": "seconds",
            },
            "feedback_count": {"value": self.feedback_count, "kind": "measured", "unit": "messages"},
        }
