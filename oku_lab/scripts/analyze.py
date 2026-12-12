"""Print a scaling summary for one OKU measurement record.

Pass --output-dir to also write JSON, CSV, and Markdown. Without it, this
command only prints. It does not modify the measurement record.
"""

from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from oku_lab.analysis.records import resolve_record
from oku_lab.analysis.report import load_record, write_reports
from oku_lab.analysis.scaling import analyze_experiment
from oku_lab.analysis.validation import validate_experiment


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Analyze an OKU reservoir measurement record.")
    parser.add_argument("record", nargs="?", type=Path)
    parser.add_argument("--reports-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    path = resolve_record(args.record, args.reports_dir)
    if path is None:
        print("error: no measurement record found", file=sys.stderr)
        return 2
    try:
        record = load_record(path)
    except OSError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    issues = validate_experiment(record, prefix=str(path))
    if issues:
        for issue in issues:
            print(issue, file=sys.stderr)
        return 1
    analysis = analyze_experiment(record)
    counts = analysis["counts"]
    print(f"experiment {analysis['source_experiment_id']}")
    print(
        f"completed {counts['completed']} aborted {counts['aborted']} "
        f"error {counts['error']}"
    )
    print(f"efficiency_groups {len(analysis['scaling_efficiency']['groups'])}")
    print(f"warnings {len(analysis['warnings'])}")
    if args.output_dir is not None:
        written = write_reports(record, args.output_dir)
        for item in written.values():
            print(item)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
