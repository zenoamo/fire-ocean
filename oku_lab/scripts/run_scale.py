"""Run the OKU phase-1 reservoir benchmark.

From the repository root:

    python -m oku_lab.scripts.run_scale --profile reservoir_smoke
    python -m oku_lab.scripts.run_scale
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from oku_lab.benchmarks.reservoir import run_profile


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="oku-reservoir",
        description="OKU phase 1: measure Fire Ocean's NumPy reversible reservoir.",
    )
    parser.add_argument(
        "--profile",
        default="reservoir_scale",
        help="Profile name in the benchmark profile file (default: reservoir_scale).",
    )
    parser.add_argument("--profile-path", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for the JSON and CSV records (default: oku_lab/reports).",
    )
    parser.add_argument("--coupling", choices=("dense", "sparse"), default=None)
    parser.add_argument(
        "--max-nodes",
        type=int,
        default=None,
        help="Skip cases whose n_per_block is above this value. The filter is recorded.",
    )
    parser.add_argument(
        "--safety-fraction",
        type=float,
        default=None,
        help="Override the profile memory safety fraction. The override is recorded.",
    )
    args = parser.parse_args(argv)
    try:
        result = run_profile(
            args.profile,
            profile_path=args.profile_path,
            output_dir=args.output_dir,
            coupling=args.coupling,
            max_nodes=args.max_nodes,
            safety_fraction=args.safety_fraction,
        )
    except (KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    errors = result["case_status_counts"].get("error", 0)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
