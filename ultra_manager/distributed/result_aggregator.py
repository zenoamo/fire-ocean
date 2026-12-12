"""Collect one result per task. Integer checks stay exact; timings use a sorted sum."""

from __future__ import annotations

from dataclasses import dataclass, field

from ultra_manager.oku_runtime.stats import summarize


class AggregateError(ValueError):
    """A result is missing, duplicated, or the wrong shape."""


@dataclass
class ResultAggregator:
    expected: set[str]
    _results: dict[str, dict] = field(default_factory=dict)
    duplicates: list[str] = field(default_factory=list)

    def add(self, result: dict) -> None:
        task_id = result.get("task_id")
        node_id = result.get("node_id")
        if not isinstance(task_id, str) or not isinstance(node_id, str):
            raise AggregateError("result needs task_id and node_id")
        mismatch = result.get("numeric_mismatch_vs_reference")
        reversible = result.get("reversible")
        if not isinstance(mismatch, dict) or mismatch.get("kind") != "measured":
            raise AggregateError("mismatch must be a measured value")
        if not isinstance(reversible, dict) or reversible.get("kind") != "measured":
            raise AggregateError("reversible must be a measured value")
        if task_id in self._results:
            self.duplicates.append(task_id)
            raise AggregateError(f"duplicate result for {task_id}")
        self._results[task_id] = {"node_id": node_id, "result": result}

    def missing(self) -> list[str]:
        return sorted(self.expected - set(self._results))

    def complete(self) -> bool:
        return not self.missing() and not self.duplicates

    def exact_ok(self) -> bool:
        if not self.complete():
            return False
        for item in self._results.values():
            result = item["result"]
            if result["numeric_mismatch_vs_reference"]["value"] != 0:
                return False
            if result["reversible"]["value"] is not True:
                return False
        return True

    def timing_summary(self) -> dict:
        values = []
        for item in self._results.values():
            timing = item["result"].get("forward_s")
            if isinstance(timing, dict) and timing.get("kind") == "measured" and isinstance(timing.get("value"), (int, float)):
                values.append(float(timing["value"]))
        return summarize(values)

    def to_dict(self) -> dict:
        ordered = {task_id: self._results[task_id] for task_id in sorted(self._results)}
        return {
            "results": ordered,
            "missing": self.missing(),
            "duplicates": list(self.duplicates),
            "exact_ok": self.exact_ok() if self.complete() else False,
            "timing": self.timing_summary(),
        }


