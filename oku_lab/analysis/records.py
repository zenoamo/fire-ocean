"""Locate measurement records without treating analysis output as input."""

from __future__ import annotations

from pathlib import Path


def default_reports_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "reports"


def raw_records(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    found = [
        path
        for path in directory.glob("oku-*.json")
        if not path.name.endswith(".analysis.json")
    ]
    return sorted(found, key=lambda path: path.stat().st_mtime)


def resolve_record(record: Path | None, reports_dir: Path | None = None) -> Path | None:
    if record is not None:
        return record if record.is_file() else None
    found = raw_records(reports_dir or default_reports_dir())
    return found[-1] if found else None
