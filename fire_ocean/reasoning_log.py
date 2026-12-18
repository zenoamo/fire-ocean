"""Append-only record of audits, refutations, and reservoir checks.

A contradicted entry stays in the log.  Its state changes.
Earlier payloads are not rewritten.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ReasoningLog:
    records: list[dict] = field(default_factory=list)

    def append(self, kind: str, payload: dict) -> int:
        index = len(self.records)
        self.records.append({
            "index": index,
            "kind": kind,
            "state": "recorded",
            "payload": payload,
        })
        return index

    def mark(self, index: int, state: str) -> None:
        if index < 0 or index >= len(self.records):
            raise IndexError("log index is outside the record")
        self.records[index]["state"] = state

    def search(self, *, kind: str | None = None,
               state: str | None = None) -> list[dict]:
        rows = self.records
        if kind is not None:
            rows = [item for item in rows if item["kind"] == kind]
        if state is not None:
            rows = [item for item in rows if item["state"] == state]
        return list(rows)

    def compare(self, left: int, right: int) -> dict:
        before = self.records[left]
        after = self.records[right]
        return {
            "left_index": left,
            "right_index": right,
            "same_payload": before["payload"] == after["payload"],
            "left_state": before["state"],
            "right_state": after["state"],
            "left_retained": left < len(self.records),
        }
