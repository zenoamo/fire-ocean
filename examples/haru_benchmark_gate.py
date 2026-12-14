"""Regression gate for the HARU benchmark freeze v1.

Runs every frozen suite (examples/haru_benchmark_freeze.py)
and compares against benchmarks/haru-freeze-v1/manifest.json
thresholds.  Exit 0 = no regression; exit 1 = false
positives above the frozen maximum or precision / recall /
routing accuracy below the frozen minimum.  Hash drift
against the freeze is a warning unless --strict-hashes.

    python examples/haru_benchmark_gate.py [--strict-hashes]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from haru_benchmark_freeze import main

if __name__ == "__main__":
    raise SystemExit(main(["--gate", *sys.argv[1:]]))
