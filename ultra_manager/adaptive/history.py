"""Append-only record of adaptive cycles."""

from __future__ import annotations

import json
from pathlib import Path


class History:
    def __init__(self) -> None:
        self.cycles: list[dict] = []

    def add(self, cycle: dict) -> None:
        self.cycles.append(cycle)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.cycles, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return path
