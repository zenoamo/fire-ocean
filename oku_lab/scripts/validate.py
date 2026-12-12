"""Validate an OKU measurement record.

Exit 2 when the arguments do not name a record. Exit 1 when a record fails
validation. The record is not modified.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from oku_lab.analysis.records import default_reports_dir, raw_records
from oku_lab.analysis.validation import (
    duplicate_id_issues,
    validate_csv_against_json,
    validate_experiment,
)


def _targets(record: Path | None, reports_dir: Path | None) -> list[Path] | None:
    if record is None:
        found = raw_records(reports_dir or default_reports_dir())
        return found or None
    if record.is_dir():
        found = raw_records(record)
        return found or None
    if record.is_file():
        return [record]
    return None


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Validate OKU measurement JSON and CSV.")
    parser.add_argument("record", nargs="?", type=Path)
    parser.add_argument("--reports-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    targets = _targets(args.record, args.reports_dir)
    if not targets:
        print("error: no measurement record found", file=sys.stderr)
        return 2
    loaded: list[tuple[str, dict]] = []
    issues = []
    for path in targets:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            issues.append(f"{path}: JSON parse error: {exc}")
            continue
        if not isinstance(data, dict):
            issues.append(f"{path}: record must be an object")
            continue
        loaded.append((str(path), data))
        issues.extend(str(issue) for issue in validate_experiment(data, prefix=str(path)))
        csv_path = path.with_suffix(".csv")
        if csv_path.is_file():
            issues.extend(str(issue) for issue in validate_csv_against_json(data, csv_path))
        else:
            issues.append(f"{csv_path}: CSV record is missing")
    issues.extend(str(issue) for issue in duplicate_id_issues(loaded))
    if issues:
        for issue in issues:
            print(issue, file=sys.stderr)
        return 1
    print(f"valid records: {len(targets)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
